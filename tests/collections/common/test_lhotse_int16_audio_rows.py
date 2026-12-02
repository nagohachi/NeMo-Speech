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

import tarfile
from dataclasses import replace

import numpy as np
import pytest
import soundfile
import torch
from lhotse import AudioSource, CutSet, MonoCut, Recording
from lhotse.audio.source import VideoInfo
from lhotse.dataset import AudioSamples

from nemo.collections.asr.modules.audio_preprocessing import INT16_AUDIO_SCALE
from nemo.collections.common.data.lhotse import audio_loading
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


# cuts without an exact int16 form, next to a 16-bit PCM cut, and the reason that the fallback warning gives
FLOAT_FALLBACK_CASES = {
    "pcm24_file": (lambda tmp_path: _make_subtype_cut(tmp_path, "PCM_24"), "its audio is PCM_24, not 16-bit PCM"),
    "float_file": (lambda tmp_path: _make_subtype_cut(tmp_path, "FLOAT"), "its audio is FLOAT, not 16-bit PCM"),
    "sampling_rate_mismatch": (
        lambda tmp_path: _make_recording(
            _write_audio(tmp_path / "talk8k.wav", 8000), 4000, sampling_rate=8000
        ).to_cut(),
        "1 channel(s) at 16000 Hz, the recording declares 1 channel at 8000 Hz",
    ),
    "channel_of_a_stereo_recording": (
        lambda tmp_path: MonoCut(
            "stereo", start=0, duration=0.5, channel=0, recording=Recording.from_file(_write_stereo(tmp_path))
        ),
        "instead of one mono source",
    ),
    "stereo_recording": (
        lambda tmp_path: Recording.from_file(_write_stereo(tmp_path)).to_cut(),
        "a MultiCut without a recording of its own",
    ),
    "tar_member": (lambda tmp_path: _make_tar_member_cut(tmp_path), "a file inside a tar archive"),
    "resampled": (lambda tmp_path: _make_mono_recording(tmp_path).resample(8000).to_cut(), "audio transforms"),
    "speed_perturbed": (
        lambda tmp_path: _make_mono_recording(tmp_path).perturb_speed(1.1).to_cut(),
        "audio transforms",
    ),
    "padded": (
        lambda tmp_path: _make_mono_recording(tmp_path).to_cut().pad(duration=1.0),
        "a MixedCut without a recording of its own",
    ),
}


@pytest.mark.unit
@pytest.mark.parametrize("case", sorted(FLOAT_FALLBACK_CASES))
@pytest.mark.parametrize("num_workers", [0, 2])
def test_a_batch_with_a_cut_without_an_exact_int16_form_is_read_as_float(
    tmp_path, float_fallback_warnings, case, num_workers
):
    """Check that one cut without an exact int16 form (another sample format, a file that its recording does not
    describe, several channels, a tar member, transforms, a MixedCut) makes the whole batch Lhotse's float32 rows,
    the 16-bit PCM cut of the batch too, and that the warning names the reason."""
    make_cut, reason = FLOAT_FALLBACK_CASES[case]
    cuts = CutSet([Recording.from_file(_write_audio(tmp_path / "pcm16.wav", 8000)).to_cut(), make_cut(tmp_path)])
    load_audio = AudioSamples(num_workers=num_workers)

    rows, read_cuts = read_unpadded_audio_rows(cuts, load_audio, prefer_int16=True)

    float_rows, float_cuts = read_unpadded_audio_rows(cuts, load_audio)
    assert [cut.id for cut in read_cuts] == [cut.id for cut in float_cuts]
    assert [row.dtype for row in rows] == [torch.float32, torch.float32]
    for row, float_row in zip(rows, float_rows, strict=True):
        assert torch.equal(row, float_row)
    assert len(float_fallback_warnings) == 1 and reason in float_fallback_warnings[0]


@pytest.mark.unit
def test_a_stereo_file_that_its_recording_declares_mono_raises_as_the_float_path_does(
    tmp_path, float_fallback_warnings
):
    """Check that a stereo file behind a mono recording falls back to the float32 path, which refuses its two-channel
    rows without mono downmix."""
    cut = _make_recording(_write_stereo(tmp_path), num_samples=8000).to_cut()
    with pytest.raises(ValueError, match="Unpadded audio rows require mono_downmix=True"):
        read_unpadded_audio_rows(CutSet([cut]), AudioSamples(), prefer_int16=True)
    assert len(float_fallback_warnings) == 1
    assert "2 channel(s) at 16000 Hz, the recording declares 1 channel" in float_fallback_warnings[0]


@pytest.mark.unit
@pytest.mark.parametrize(
    "source,reason",
    [
        (AudioSource(type="url", channels=[0], source="https://example.invalid/talk.wav"), "of type 'url'"),
        (
            AudioSource(
                type="file", channels=[0], source="talk.mp4", video=VideoInfo(fps=25, num_frames=13, height=8, width=8)
            ),
            "a recording with video",
        ),
    ],
    ids=["url", "video"],
)
def test_sources_without_an_exact_int16_form_go_to_the_float_path(
    tmp_path, monkeypatch, float_fallback_warnings, source, reason
):
    """Check that a URL source and a recording with video are handed to the float32 reader (a stand-in here, which
    the test needs no network or video decoder for) before any audio is read as int16."""
    float_reads = []

    def read_float(cuts, **kwargs):
        float_reads.append([cut.id for cut in cuts])
        raise RuntimeError("the float32 reader")

    monkeypatch.setattr(audio_loading, "read_audio_from_cuts", read_float)
    monkeypatch.setattr(audio_loading, "_read_int16_rows", lambda *args, **kwargs: pytest.fail("read as int16"))
    cut = replace(_make_mono_recording(tmp_path), id="other", sources=[source]).to_cut()
    with pytest.raises(RuntimeError, match="the float32 reader"):
        read_unpadded_audio_rows(CutSet([cut]), AudioSamples(), prefer_int16=True)
    assert float_reads == [[cut.id]]
    assert len(float_fallback_warnings) == 1 and reason in float_fallback_warnings[0]


@pytest.mark.unit
def test_the_float_fallback_is_reported_once_per_process(tmp_path, float_fallback_warnings):
    """Check that only the first batch read as float32 for lack of an int16 form logs the warning."""
    cuts = CutSet([_make_subtype_cut(tmp_path, "PCM_24")])
    for _ in range(3):
        read_unpadded_audio_rows(cuts, AudioSamples(), prefer_int16=True)
    assert len(float_fallback_warnings) == 1


@pytest.fixture
def float_fallback_warnings(monkeypatch):
    """Collect the warnings of the float32 fallback, with the once-per-process report reset."""
    warnings = []
    monkeypatch.setattr(audio_loading, "_has_warned_about_float_fallback", False)
    monkeypatch.setattr(audio_loading.logging, "warning", lambda msg, *args, **kwargs: warnings.append(str(msg)))
    return warnings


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


def _write_stereo(tmp_path):
    path = tmp_path / "stereo.wav"
    soundfile.write(path, np.zeros((8000, 2), dtype=np.int16), SAMPLING_RATE, subtype="PCM_16")
    return str(path)


def _make_mono_recording(tmp_path):
    return Recording.from_file(_write_audio(tmp_path / "talk.wav", num_samples=8000))


def _make_subtype_cut(tmp_path, subtype):
    return Recording.from_file(_write_audio(tmp_path / f"{subtype}.wav", 8000, subtype=subtype)).to_cut()


def _make_tar_member_cut(tmp_path):
    """Return a cut of a 16-bit PCM file inside a tar archive, which Lhotse reads through a ``.tar/`` path."""
    path = _write_audio(tmp_path / "member.wav", num_samples=8000)
    with tarfile.open(tmp_path / "shard.tar", "w") as archive:
        archive.add(path, arcname="member.wav")
    return _make_recording(f"{tmp_path}/shard.tar/member.wav", num_samples=8000).to_cut()
