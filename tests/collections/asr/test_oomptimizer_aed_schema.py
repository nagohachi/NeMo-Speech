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

"""The OOMptimizer profiling batches of the AED model: their sizes, and a training step on them with and without
the prompt loss mask (``use_loss_mask_for_prompt``) and with the auxiliary CTC loss."""

import importlib
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import open_dict

from nemo.collections.asr.models.aed_multitask_models import EncDecMultiTaskModel

from tests.collections.asr.test_aed_aux_ctc import CTC_DECODER_CONFIG

# the AED model fixture that the other AED tests share
from tests.collections.asr.test_asr_multitask_model_bpe import asr_model  # noqa: F401

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts" / "speech_recognition"


@pytest.fixture(scope="module", name="oomptimizer")
def load_oomptimizer():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield importlib.import_module("oomptimizer")
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.mark.unit
@pytest.mark.parametrize("seq_length,expected", [("input", 16000), ("output", 12), (1, 1), (5, 5)])
def test_seq_length_of_a_schema_item(oomptimizer, seq_length, expected):
    """Check that a schema item gets the input or output length of the bucket, or its own integer length."""
    item = {"name": "x", "seq_length": seq_length}
    assert oomptimizer.ProfilingBatchGenerator._get_seq_length(item, 16000, 12) == expected


@pytest.mark.unit
@pytest.mark.parametrize("seq_length", [0, -1, True, "inptu", 1.5, None])
def test_seq_length_refuses_values_it_cannot_use(oomptimizer, seq_length):
    """Check that a length below 1, a bool, an unknown name and other types raise ValueError."""
    with pytest.raises(ValueError, match="seq_length of 'x'"):
        oomptimizer.ProfilingBatchGenerator._get_seq_length({"name": "x", "seq_length": seq_length}, 16000, 12)


@pytest.mark.unit
def test_aed_oomptimizer_batch_has_the_bucket_sizes_and_a_one_token_prompt(asr_model, oomptimizer):
    """Check that the items that follow the bucket get the input and output lengths, and the prompt one token."""
    generator = oomptimizer.ProfilingBatchGenerator(asr_model.oomptimizer_schema, start_batch_size=3, device="cpu")
    batch = generator(input_seq_length=16000, output_seq_length=12)
    assert batch.audio.shape == (3, 16000) and batch.audio_lens.tolist() == [16000] * 3
    assert batch.prompted_transcript.shape == (3, 12) and batch.prompted_transcript_lens.tolist() == [12] * 3
    assert batch.prompt.shape == (3, 1) and batch.prompt_lens.tolist() == [1] * 3


@pytest.mark.unit
def test_aed_oomptimizer_batch_trains_with_and_without_the_prompt_loss_mask(asr_model, oomptimizer):
    """Check that a training step runs on the profiling batch with use_loss_mask_for_prompt, which reads the prompt
    lengths, and gives the loss without the mask: a one-token prompt leaves every token in the loss."""
    asr_model.eval()  # no dropout, so that the two losses are comparable
    # training_batch metrics greedy-decode the random tokens of the batch, which takes long and is not under test
    asr_model.metric.eval = lambda **kwargs: {}
    generator = oomptimizer.ProfilingBatchGenerator(asr_model.oomptimizer_schema, start_batch_size=3, device="cpu")
    torch.manual_seed(0)
    batch = generator(input_seq_length=16000, output_seq_length=12)
    pad_id = asr_model.tokenizer.pad_id
    # without the mask the loss skips labels equal to pad_id, which the length mask keeps: avoid pad_id in the random
    # tokens so that both losses count the same tokens
    batch.prompted_transcript[batch.prompted_transcript == pad_id] = (pad_id + 1) % asr_model.tokenizer.vocab_size
    losses = []
    for use_loss_mask_for_prompt in (False, True):
        with open_dict(asr_model.cfg):
            asr_model.cfg.use_loss_mask_for_prompt = use_loss_mask_for_prompt
        with torch.no_grad():
            losses.append(asr_model.training_step(batch, batch_nb=0)["loss"])
    assert torch.isfinite(losses[1])
    torch.testing.assert_close(losses[1], losses[0])


@pytest.mark.unit
def test_aed_oomptimizer_batch_trains_with_aux_ctc(asr_model, oomptimizer):
    """Check that the schema generates the transcripts as labels, which the auxiliary CTC loss reads."""
    cfg = asr_model.cfg.copy()
    with open_dict(cfg):
        cfg.aux_ctc = {"ctc_loss_weight": 0.3, "decoder": CTC_DECODER_CONFIG}
    model = EncDecMultiTaskModel(cfg=cfg)
    model.configure_optimizers()
    model.metric.eval = lambda **kwargs: {}
    generator = oomptimizer.ProfilingBatchGenerator(model.oomptimizer_schema, start_batch_size=3, device="cpu")

    batch = generator(input_seq_length=16000, output_seq_length=12)

    assert batch.transcript.shape == (3, 12)
    assert batch.transcript_lens.tolist() == [12, 12, 12]
    # without labels for the transcripts, the CTC targets of the batch are empty and the step raises IndexError
    loss = model.training_step(batch, batch_nb=0)["loss"]
    assert torch.isfinite(loss)
