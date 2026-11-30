# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The auxiliary CTC loss of the AED model (``model.aux_ctc``) in its padded training step."""

import math
from pathlib import Path

import pytest
import torch
from lhotse import CutSet, SupervisionSegment
from lhotse.testing.dummies import dummy_cut
from lhotse.utils import fastcopy
from omegaconf import OmegaConf, open_dict

from nemo.collections.asr.data.audio_to_text_lhotse_prompted import PromptedAudioToTextLhotseDataset
from nemo.collections.asr.models.aed_multitask_models import EncDecMultiTaskModel
from nemo.collections.common.prompts.canary import CanaryPromptFormatter

# the AED model fixture of the padded tests
from tests.collections.asr.test_asr_multitask_model_bpe import asr_model  # noqa: F401

# the CTC head section of the hybrid RNNT-CTC configs, which aux_ctc takes as it is
CTC_DECODER_CONFIG = {
    "_target_": "nemo.collections.asr.modules.ConvASRDecoder",
    "feat_in": None,
    "num_classes": -1,
    "vocabulary": [],
}
HYBRID_CONFIG_PATH = (
    Path(__file__).parents[3]
    / "examples/asr/conf/fastconformer/hybrid_transducer_ctc/fastconformer_hybrid_transducer_ctc_bpe.yaml"
)


@pytest.fixture(name="cuts")
def make_cuts():
    texts = ["short", "a very long transcript", "mid length text"]
    durations = [1.0, 5.0, 2.3]
    cuts = []
    for idx, (text, duration) in enumerate(zip(texts, durations)):
        cut = dummy_cut(
            idx,
            duration=duration,
            recording_duration=duration,
            with_data=True,
            supervisions=[
                SupervisionSegment(
                    id=f"cut-{idx}", recording_id=f"cut-{idx}", start=0, duration=duration, text=text, language="en"
                )
            ],
        )
        cut.source_lang = "en"
        cut.target_lang = "en"
        cut.task = "asr"
        cut.pnc = "no"
        cuts.append(cut)
    return CutSet(cuts)


@pytest.fixture(name="asr_model_ctc")
def make_asr_model_ctc(asr_model):
    """Build the AED model of the padded tests with an auxiliary CTC loss."""
    cfg = asr_model.cfg.copy()
    with open_dict(cfg):
        cfg.aux_ctc = {"ctc_loss_weight": 0.3, "decoder": CTC_DECODER_CONFIG}
    model = EncDecMultiTaskModel(cfg=cfg)
    model.configure_optimizers()
    model.metric.eval = lambda **kwargs: {}
    return model


@pytest.mark.unit
def test_validation_loss_is_the_attention_loss_without_ctc(asr_model_ctc, cuts, monkeypatch):
    """Check that val_loss of a model with aux_ctc is the attention loss alone: the training loss of the same batch
    with the CTC weight set to 0, not the mixed training loss."""
    asr_model_ctc.eval()
    batch = _make_padded_dataset(asr_model_ctc)[cuts]
    with torch.no_grad():
        val_loss = asr_model_ctc.validation_pass(batch, batch_idx=0)["val_loss"]
        mixed_loss = asr_model_ctc.training_step(batch, batch_nb=0)["loss"]
        monkeypatch.setattr(asr_model_ctc, "ctc_loss_weight", 0.0)
        attention_loss = asr_model_ctc.training_step(batch, batch_nb=0)["loss"]
    torch.testing.assert_close(val_loss, attention_loss)
    assert not torch.allclose(val_loss, mixed_loss)


@pytest.mark.unit
def test_padded_training_step_mixes_attention_and_ctc_losses(asr_model_ctc, cuts, monkeypatch):
    """Check that the padded step trains on 0.7 * attention loss + 0.3 * CTC loss, the CTC loss computed here
    from the encoder output, and that the CTC head gets gradients."""
    asr_model_ctc.eval()
    batch = _make_padded_dataset(asr_model_ctc)[cuts]
    loss = asr_model_ctc.training_step(batch, batch_nb=0)["loss"]
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in asr_model_ctc.ctc_decoder.parameters())
    with torch.no_grad():
        input_ids, _ = batch.get_decoder_inputs_outputs()
        _, encoded_len, _, _, encoded = asr_model_ctc._forward(
            input_signal=batch.audio,
            input_signal_length=batch.audio_lens,
            transcript=input_ids,
            transcript_length=batch.prompted_transcript_lens - 1,
        )
        ctc_loss = asr_model_ctc.ctc_loss(
            log_probs=asr_model_ctc.ctc_decoder(encoder_output=encoded),
            targets=batch.transcript,
            input_lengths=encoded_len,
            target_lengths=batch.transcript_lens,  # the answers end without the end-of-text token
        )
        monkeypatch.setattr(asr_model_ctc, "ctc_loss_weight", 0.0)
        attention_loss = asr_model_ctc.training_step(batch, batch_nb=0)["loss"]
    assert torch.isfinite(ctc_loss) and ctc_loss > 0
    torch.testing.assert_close(loss.detach(), 0.7 * attention_loss + 0.3 * ctc_loss)


@pytest.mark.unit
@pytest.mark.parametrize("zero_infinity", [None, False])
def test_training_loss_with_a_transcript_too_long_for_its_frames(asr_model, cuts, zero_infinity):
    """Check, through training_step, that a transcript with more tokens than its utterance has encoder frames gets
    a zero CTC loss by default, as in the hybrid RNNT-CTC models, so that the training loss stays finite, and that
    aux_ctc.zero_infinity: false makes the loss infinite instead."""
    aux_ctc_config = {"ctc_loss_weight": 0.3, "decoder": CTC_DECODER_CONFIG}
    if zero_infinity is not None:
        aux_ctc_config["zero_infinity"] = zero_infinity
    cfg = asr_model.cfg.copy()
    with open_dict(cfg):
        cfg.aux_ctc = aux_ctc_config
    model = EncDecMultiTaskModel(cfg=cfg).eval()
    model.configure_optimizers()
    model.metric.eval = lambda **kwargs: {}
    short_cut = cuts[0].truncate(duration=0.1)  # 0.1 s of audio, a few encoder frames
    too_long = fastcopy(short_cut.supervisions[0], duration=0.1, text="a long transcript for so short a cut")
    batch = _make_padded_dataset(model)[CutSet([fastcopy(short_cut, supervisions=[too_long]), cuts[1]])]
    with torch.no_grad():
        _, encoded_len, *_ = model._forward(
            input_signal=batch.audio,
            input_signal_length=batch.audio_lens,
            transcript=batch.get_decoder_inputs_outputs()[0],
            transcript_length=batch.prompted_transcript_lens - 1,
        )
        loss = model.training_step(batch, batch_nb=0)["loss"]
    assert batch.transcript_lens[0] > encoded_len[0]  # more tokens than frames
    assert bool(torch.isfinite(loss)) == (zero_infinity is None)


@pytest.mark.unit
def test_change_vocabulary_rebuilds_the_ctc_head(asr_model_ctc):
    """Check that change_vocabulary rebuilds the CTC head and its blank for the new vocabulary, with the configured
    reduction."""
    old_classes = asr_model_ctc.ctc_decoder.num_classes_with_blank
    tokenizer_cfg = asr_model_ctc.cfg.tokenizer.copy()
    with open_dict(tokenizer_cfg):
        del tokenizer_cfg.langs["de"]

    asr_model_ctc.change_vocabulary(new_tokenizer_dir=tokenizer_cfg, new_tokenizer_type="agg")

    vocab_size = 8 * math.ceil(asr_model_ctc.tokenizer.vocab_size / 8)
    assert asr_model_ctc.ctc_decoder.num_classes_with_blank == vocab_size + 1 != old_classes
    assert asr_model_ctc.ctc_loss.blank == vocab_size
    assert asr_model_ctc.ctc_loss.config_reduction == "mean_batch"
    assert asr_model_ctc.cfg.aux_ctc.decoder.num_classes == vocab_size


@pytest.mark.unit
def test_change_vocabulary_checks_the_aux_ctc_config_again(asr_model_ctc):
    """Check that change_vocabulary builds the CTC head from the aux_ctc config only after checking it again, so a
    config changed after construction cannot bypass the check."""
    tokenizer_cfg = asr_model_ctc.cfg.tokenizer.copy()
    with open_dict(tokenizer_cfg):
        del tokenizer_cfg.langs["de"]
    with open_dict(asr_model_ctc.cfg):
        asr_model_ctc.cfg.aux_ctc.ctc_reduction = "median"
    with pytest.raises(ValueError, match="ctc_reduction"):
        asr_model_ctc.change_vocabulary(new_tokenizer_dir=tokenizer_cfg, new_tokenizer_type="agg")


@pytest.mark.unit
def test_model_without_aux_ctc_has_no_ctc_head(asr_model):
    """Check that without aux_ctc the model builds no CTC head or loss and its state dict gains no key, so that
    released checkpoints load and train as before."""
    assert "aux_ctc" not in asr_model.cfg
    assert asr_model.ctc_loss_weight == 0.0
    assert not hasattr(asr_model, "ctc_decoder") and not hasattr(asr_model, "ctc_loss")
    assert not any(key.startswith("ctc_") for key in asr_model.state_dict())


@pytest.mark.unit
def test_aux_ctc_takes_the_section_of_a_hybrid_config(asr_model):
    """Check that the aux_ctc section of a hybrid RNNT-CTC config, without the CTC decoding of its validation, builds
    the CTC head with the hybrid defaults: the decoder gets the encoder output size and the tokenizer's classes,
    written back to the config, and the loss is reduced by mean_batch with zero_infinity."""
    hybrid_aux_ctc = OmegaConf.load(HYBRID_CONFIG_PATH).model.aux_ctc
    with open_dict(hybrid_aux_ctc):
        del hybrid_aux_ctc.decoding, hybrid_aux_ctc.use_cer, hybrid_aux_ctc.ctc_reduction
    cfg = asr_model.cfg.copy()
    with open_dict(cfg):
        cfg.aux_ctc = hybrid_aux_ctc
    model = EncDecMultiTaskModel(cfg=cfg)

    vocab_size = 8 * math.ceil(model.tokenizer.vocab_size / 8)
    assert model.ctc_loss_weight == hybrid_aux_ctc.ctc_loss_weight
    assert model.ctc_decoder.num_classes_with_blank == vocab_size + 1
    assert model.cfg.aux_ctc.decoder.feat_in == model.encoder._feat_out
    assert model.cfg.aux_ctc.decoder.num_classes == vocab_size
    assert model.ctc_loss.config_reduction == "mean_batch" and model.ctc_loss.zero_infinity
    cfg.aux_ctc = {"decoder": CTC_DECODER_CONFIG}
    assert EncDecMultiTaskModel(cfg=cfg).ctc_loss_weight == 0.5


@pytest.mark.unit
def test_aux_ctc_refuses_the_ctc_decoding_of_a_hybrid_config(asr_model):
    """Check that the CTC decoding keys of a hybrid aux_ctc section, which configure a validation that the AED model
    does not run, raise at construction instead of being ignored."""
    cfg = asr_model.cfg.copy()
    with open_dict(cfg):
        cfg.aux_ctc = OmegaConf.load(HYBRID_CONFIG_PATH).model.aux_ctc
    with pytest.raises(ValueError, match=r"\['decoding', 'use_cer'\].*attention decoder only"):
        EncDecMultiTaskModel(cfg=cfg)


@pytest.mark.unit
@pytest.mark.parametrize(
    "aux_ctc_config,message",
    [
        ({"ctc_loss_weight": 0.3}, "aux_ctc.decoder must be the config of the CTC head"),
        ({"ctc_loss_weight": 0.3, "decoder": CTC_DECODER_CONFIG, "blank": 0}, "does not read: \\['blank'\\]"),
        ({"ctc_loss_weight": -0.1, "decoder": CTC_DECODER_CONFIG}, "between 0 and 1, both excluded"),
        ({"ctc_loss_weight": 0.0, "decoder": CTC_DECODER_CONFIG}, "between 0 and 1, both excluded"),
        ({"ctc_loss_weight": 1.0, "decoder": CTC_DECODER_CONFIG}, "between 0 and 1, both excluded"),
        ({"ctc_loss_weight": None, "decoder": CTC_DECODER_CONFIG}, "between 0 and 1, both excluded"),
        ({"decoder": CTC_DECODER_CONFIG, "ctc_reduction": "none"}, "ctc_reduction must be one of"),
        ({"decoder": CTC_DECODER_CONFIG, "zero_infinity": "yes"}, "zero_infinity must be a bool"),
        ({"decoder": CTC_DECODER_CONFIG | {"num_classes": 5}}, "num_classes is 5"),
        ({"decoder": CTC_DECODER_CONFIG | {"vocabulary": ["a", "b"]}}, "vocabulary has 2 entries"),
    ],
    ids=[
        "no_decoder",
        "unknown_key",
        "negative_weight",
        "zero_weight",
        "weight_one",
        "weight_none",
        "unknown_reduction",
        "zero_infinity_not_bool",
        "num_classes_of_another_vocabulary",
        "vocabulary_of_another_size",
    ],
)
def test_aux_ctc_rejects_values_it_cannot_apply(asr_model, aux_ctc_config, message):
    """Check that an aux_ctc value the model cannot apply as written raises at construction with a message."""
    cfg = asr_model.cfg.copy()
    with open_dict(cfg):
        cfg.aux_ctc = aux_ctc_config
    with pytest.raises(ValueError, match=message):
        EncDecMultiTaskModel(cfg=cfg)


def _make_padded_dataset(model):
    return PromptedAudioToTextLhotseDataset(tokenizer=model.tokenizer, prompt=CanaryPromptFormatter(model.tokenizer))
