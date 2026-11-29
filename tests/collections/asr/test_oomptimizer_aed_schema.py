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

"""The OOMptimizer batches of the AED model train, also with the prompt loss mask."""

import importlib
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import open_dict

# the AED model fixture of the padded tests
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
@pytest.mark.parametrize("use_loss_mask_for_prompt", [False, True])
def test_aed_oomptimizer_batch_trains(asr_model, oomptimizer, use_loss_mask_for_prompt):
    with open_dict(asr_model.cfg):
        asr_model.cfg.use_loss_mask_for_prompt = use_loss_mask_for_prompt
    asr_model.metric.eval = lambda **kwargs: {}
    generator = oomptimizer.ProfilingBatchGenerator(asr_model.oomptimizer_schema, start_batch_size=3, device="cpu")

    batch = generator(input_seq_length=16000, output_seq_length=12)

    assert batch.prompt_lens.tolist() == [1, 1, 1]
    loss = asr_model.training_step(batch, batch_nb=0)["loss"]
    assert torch.isfinite(loss)
