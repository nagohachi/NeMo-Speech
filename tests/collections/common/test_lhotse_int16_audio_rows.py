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

"""``read_unpadded_audio_rows(prefer_int16=True)`` against the float32 samples that Lhotse reads."""

from dataclasses import replace

import numpy as np
import pytest
import soundfile
import torch
from lhotse import AudioSource, CutSet, MonoCut, Recording
from lhotse.audio.source import VideoInfo
from lhotse.dataset import AudioSamples

from nemo.collections.asr.modules.audio_preprocessing import INT16_AUDIO_SCALE
from nemo.collections.common.data.lhotse.audio_loading import read_unpadded_audio_rows

SAMPLING_RATE = 16000


@pytest.mark.unit
@pytest.mark.parametrize("source_type", ["file", "memory"])
def test_int16_rows_scale_to_the_float_rows_of_whole_and_partial_cuts(tmp_path, source_type):
    """Check that int16 rows divided by INT16_AUDIO_SCALE are Lhotse's float32 rows, for a whole cut and for cuts
    with an offset and a duration, read from a file or from memory."""
    recording = Recording.from_file(_write_audio(tmp_path / "talk.wav", num_samples=24000))
    if source_type == "memory":
        recording = recording.move_to_memory()
    whole_cut = recording.to_cut()
    cuts = CutSet([whole_cut, whole_cut.truncate(offset=0.37, duration=0.5), whole_cut.truncate(offset=1.0)])

    float_rows, _ = read_unpadded_audio_rows(cuts, AudioSamples())
    int16_rows, int16_cuts = read_unpadded_audio_rows(cuts, AudioSamples(), prefer_int16=True)

    assert [cut.id for cut in int16_cuts] == [cut.id for cut in cuts]
    assert [row.numel() for row in int16_rows] == [24000, 8000, 8000]
    for int16_row, float_row in zip(int16_rows, float_rows):
        assert int16_row.dtype == torch.int16
        assert torch.equal(int16_row.to(torch.float32) / INT16_AUDIO_SCALE, float_row)


@pytest.mark.unit
def test_int16_rows_pad_a_slightly_short_file_as_lhotse_does(tmp_path):
    """Check that a file a few samples shorter than its recording declares gets Lhotse's length correction."""
    path = _write_audio(tmp_path / "short.wav", num_samples=15998)
    cuts = CutSet([_make_recording(path, num_samples=16000).to_cut()])

    float_rows, _ = read_unpadded_audio_rows(cuts, AudioSamples())
    int16_rows, _ = read_unpadded_audio_rows(cuts, AudioSamples(), prefer_int16=True)

    assert int16_rows[0].numel() == float_rows[0].numel() == 16000
    assert torch.equal(int16_rows[0].to(torch.float32) / INT16_AUDIO_SCALE, float_rows[0])


@pytest.mark.unit
def test_int16_rows_raise_for_a_file_shorter_than_the_cut(tmp_path):
    """Check that a cut that requests more audio than the file has, beyond Lhotse's duration mismatch tolerance,
    raises instead of returning padded samples."""
    path = _write_audio(tmp_path / "short.wav", num_samples=16000)
    cut = _make_recording(path, num_samples=64000).to_cut().truncate(offset=0.5, duration=2.0)
    with pytest.raises(ValueError, match="requests 2.0 s"):
        read_unpadded_audio_rows(CutSet([cut]), AudioSamples(), prefer_int16=True)


@pytest.mark.unit
@pytest.mark.parametrize("subtype", ["PCM_24", "FLOAT"])
def test_a_batch_with_audio_that_is_not_16_bit_pcm_is_read_as_float(tmp_path, subtype):
    """Check that one file whose samples int16 would quantize makes the whole batch Lhotse's float32 rows, the
    16-bit PCM file of the batch too."""
    pcm16_cut = Recording.from_file(_write_audio(tmp_path / "pcm16.wav", 8000)).to_cut()
    other_cut = Recording.from_file(_write_audio(tmp_path / "other.wav", 8000, subtype=subtype)).to_cut()
    _assert_read_as_float(CutSet([pcm16_cut, other_cut]), AudioSamples())


@pytest.mark.unit
@pytest.mark.parametrize("fault_tolerant", [False, True])
def test_a_file_that_differs_from_its_recording_is_read_as_lhotse_reads_it(tmp_path, fault_tolerant):
    """Check that a file whose sampling rate or channel count differs from what its recording declares, which has
    no exact int16 form, is read by the float32 path: the same rows or the same error as without prefer_int16."""
    resampled_path = _write_audio(tmp_path / "talk.wav", num_samples=8000)
    stereo_path = tmp_path / "stereo.wav"
    soundfile.write(stereo_path, np.zeros((8000, 2), dtype=np.int16), SAMPLING_RATE, subtype="PCM_16")
    for cut in (
        _make_recording(resampled_path, num_samples=4000, sampling_rate=8000).to_cut(),
        _make_recording(stereo_path, num_samples=8000).to_cut(),
    ):
        _assert_read_as_float(CutSet([cut]), AudioSamples(fault_tolerant=fault_tolerant))


@pytest.mark.unit
@pytest.mark.parametrize("fault_tolerant", [False, True])
def test_cuts_without_an_exact_int16_form_are_read_as_float(tmp_path, fault_tolerant):
    """Check that a stereo recording, a file inside a tar archive, audio transforms, a recording with video, a URL
    source and cuts without a recording of their own are read by the float32 path, next to a 16-bit PCM cut:
    the same rows or the same error as without prefer_int16."""
    stereo_path = tmp_path / "stereo.wav"
    soundfile.write(stereo_path, np.zeros((8000, 2), dtype=np.int16), SAMPLING_RATE, subtype="PCM_16")
    tar_member = _make_recording(f"{tmp_path}/shard.tar/talk.wav", num_samples=8000).to_cut()
    stereo_recording = Recording.from_file(stereo_path)
    mono_recording = Recording.from_file(_write_audio(tmp_path / "talk.wav", num_samples=8000))
    mono_cut = mono_recording.to_cut()
    video_source = AudioSource(
        type="file",
        channels=[0],
        source=str(tmp_path / "talk.mp4"),
        video=VideoInfo(fps=25, num_frames=13, height=8, width=8),
    )
    url_source = AudioSource(type="url", channels=[0], source="https://example.invalid/talk.wav")
    load_audio = AudioSamples(fault_tolerant=fault_tolerant)
    for cut in (
        MonoCut("stereo", start=0, duration=0.5, channel=0, recording=stereo_recording),
        stereo_recording.to_cut(),
        tar_member,
        mono_recording.resample(8000).to_cut(),
        mono_recording.perturb_speed(1.1).to_cut(),
        replace(mono_recording, id="video", sources=[video_source]).to_cut(),
        replace(mono_recording, id="url", sources=[url_source]).to_cut(),
        mono_cut.pad(duration=1.0),
    ):
        _assert_read_as_float(CutSet([mono_cut, cut]), load_audio)


@pytest.mark.unit
def test_int16_rows_from_worker_threads_keep_the_order_of_the_cuts_that_load(tmp_path):
    """Check that with num_workers > 0 (the reads run in an executor) the int16 rows still equal the float32 rows of
    whole and partial cuts in order, and a cut whose file is missing is dropped from rows and cuts with
    fault-tolerant loading."""
    recording = Recording.from_file(_write_audio(tmp_path / "talk.wav", num_samples=24000))
    whole_cut = recording.to_cut()
    missing_cut = _make_recording(tmp_path / "missing.wav", num_samples=8000).to_cut()
    cuts = CutSet([whole_cut, missing_cut, whole_cut.truncate(offset=0.37, duration=0.5)])
    load_audio = AudioSamples(num_workers=2, fault_tolerant=True)

    float_rows, _ = read_unpadded_audio_rows(cuts, load_audio)
    int16_rows, int16_cuts = read_unpadded_audio_rows(cuts, load_audio, prefer_int16=True)

    assert [cut.id for cut in int16_cuts] == [whole_cut.id, cuts[2].id]
    assert [row.numel() for row in int16_rows] == [24000, 8000]
    for int16_row, float_row in zip(int16_rows, float_rows, strict=True):
        assert torch.equal(int16_row.to(torch.float32) / INT16_AUDIO_SCALE, float_row)


@pytest.mark.unit
def test_a_batch_with_audio_that_is_not_16_bit_pcm_is_read_as_float_from_worker_threads(tmp_path):
    """Check the float32 fallback when the int16 reads run in worker threads (num_workers > 0)."""
    cuts = CutSet(
        [
            Recording.from_file(_write_audio(tmp_path / "pcm16.wav", 8000)).to_cut(),
            Recording.from_file(_write_audio(tmp_path / "pcm24.wav", 8000, subtype="PCM_24")).to_cut(),
        ]
    )
    _assert_read_as_float(cuts, AudioSamples(num_workers=2, fault_tolerant=True))


def _write_audio(path, num_samples, subtype="PCM_16"):
    """Write a mono file of random samples and return its path."""
    samples = np.random.default_rng(0).uniform(-0.5, 0.5, num_samples)
    soundfile.write(path, samples, SAMPLING_RATE, subtype=subtype)
    return str(path)


def _make_recording(path, num_samples, sampling_rate=SAMPLING_RATE):
    """Return a mono recording of ``path`` that declares ``num_samples`` at ``sampling_rate``."""
    return Recording(
        id="talk",
        sources=[AudioSource(type="file", channels=[0], source=str(path))],
        sampling_rate=sampling_rate,
        num_samples=num_samples,
        duration=num_samples / sampling_rate,
    )


def _assert_read_as_float(cuts, load_audio):
    """Assert that prefer_int16 reads ``cuts`` as the float32 path does: the same float32 rows and cuts, or the same
    error."""
    try:
        float_rows, float_cuts = read_unpadded_audio_rows(cuts, load_audio)
    except Exception as error:
        with pytest.raises(type(error)):
            read_unpadded_audio_rows(cuts, load_audio, prefer_int16=True)
        return
    rows, read_cuts = read_unpadded_audio_rows(cuts, load_audio, prefer_int16=True)
    assert [cut.id for cut in read_cuts] == [cut.id for cut in float_cuts]
    assert len(rows) == len(float_rows)
    for row, float_row in zip(rows, float_rows):
        assert row.dtype == torch.float32
        assert torch.equal(row, float_row)
