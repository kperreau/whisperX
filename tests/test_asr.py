"""Exercise the real batching pipeline without downloading inference models."""

from types import SimpleNamespace, MethodType
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from whisperx import asr
from whisperx.diarize import Segment
from whisperx.vads.silero import Silero
from whisperx.vads.vad import Vad


class FakeVad(Vad):
    @staticmethod
    def preprocess_audio(audio):
        return audio

    def __call__(self, audio):
        return [Segment(0, 1), Segment(2, 3), Segment(4, 5)]


def test_silero_loads_cached_model_without_github_request(monkeypatch, tmp_path):
    cached_repo = tmp_path / "snakers4_silero-vad_master"
    cached_repo.mkdir()
    (cached_repo / "hubconf.py").write_text(
        "def silero_vad(onnx=False):\n"
        "    return 'cached model', (None, None, None, None, None)\n"
    )
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))

    def reject_request(*args, **kwargs):
        pytest.fail("Torch Hub made a network request despite an existing Silero cache")

    monkeypatch.setattr(torch.hub, "urlopen", reject_request)
    vad = Silero(vad_onset=0.5, chunk_size=30)
    assert vad.vad_pipeline == "cached model"


@pytest.mark.parametrize("device, device_index, compute_type, mps_supported, expected_asr, expected_vad", [
    ("cpu", 0, "default", False, ("cpu", 0, "int8"), "cpu"),
    ("cuda", 3, "default", False, ("cuda", 3, "float16"), "cuda:3"),
    ("cuda", [1, 2], "default", False, ("cuda", [1, 2], "float16"), "cuda:1"),
    ("cuda:2", 0, "default", False, ("cuda", 2, "float16"), "cuda:2"),
    ("mps", 0, "default", True, ("mps", 0, "float32"), "mps"),
    ("mps", 0, "default", False, ("cpu", 0, "int8"), "mps"),
    ("mps", 0, "float16", False, ("cpu", 0, "float32"), "mps"),
])
def test_load_model_routes_asr_and_vad_devices(
    monkeypatch, device, device_index, compute_type, mps_supported, expected_asr, expected_vad
):
    whisper_model = Mock(return_value=SimpleNamespace(model=SimpleNamespace(is_multilingual=True)))
    pyannote = Mock()
    monkeypatch.setattr(asr, "WhisperModel", whisper_model)
    monkeypatch.setattr(asr, "Pyannote", pyannote)
    compute_types = Mock(return_value={"float32"}) if mps_supported else Mock(side_effect=ValueError)
    monkeypatch.setattr(asr.ctranslate2, "get_supported_compute_types", compute_types)

    pipeline = asr.load_model("tiny", device, device_index=device_index, compute_type=compute_type)

    asr_kwargs = whisper_model.call_args.kwargs
    assert (asr_kwargs["device"], asr_kwargs["device_index"], asr_kwargs["compute_type"]) == expected_asr
    assert str(pyannote.call_args.args[0]) == expected_vad
    assert pipeline.options.beam_size == (1 if expected_asr[0] == "cpu" else 5)


@pytest.fixture
def pipeline(monkeypatch):
    def generate(features, tokenizer, options, previous_batch_context_tokens=None):
        assert 7 in options.suppress_tokens
        return {"text": ["hello"] * len(features), "avg_logprob": [-0.5] * len(features),
                "tokens": [[1]] * len(features)}

    model = SimpleNamespace(
        model=SimpleNamespace(is_multilingual=True),
        hf_tokenizer=None,
        feat_kwargs={"feature_size": 80},
        generate_segment_batched=generate,
    )
    monkeypatch.setattr(asr, "Tokenizer", lambda *args, task, language: SimpleNamespace(
        language_code=language, task=task))
    monkeypatch.setattr(asr, "find_numeral_symbol_tokens", lambda tokenizer: [7])
    result = asr.load_model("tiny", "cpu", model=model, vad_model=FakeVad(0.5),
                            asr_options={"suppress_numerals": True})
    monkeypatch.setattr(result, "detect_language", lambda audio: "en")
    return result


@pytest.mark.parametrize("batch_size", [None, 1, 2, 4])
def test_transcription_batches_keep_text_and_timestamps(pipeline, batch_size):
    options = pipeline.options
    progress = []
    result = pipeline.transcribe(np.zeros(5 * 16000, dtype=np.float32), batch_size=batch_size,
                                 chunk_size=1, progress_callback=progress.append)
    assert [segment["text"] for segment in result["segments"]] == ["hello"] * 3
    assert [segment["start"] for segment in result["segments"]] == [0, 2, 4]
    assert [segment["end"] for segment in result["segments"]] == [1, 3, 5]
    assert [segment["avg_logprob"] for segment in result["segments"]] == [-0.5] * 3
    assert result["language"] == "en"
    assert progress == pytest.approx([100 / 3, 200 / 3, 100])
    assert pipeline.tokenizer is None
    assert pipeline.options is options


@pytest.mark.parametrize("failure", ["inference", "callback"])
@pytest.mark.parametrize("interleaved_context", [False, True])
def test_transcription_restores_state_after_failure(pipeline, monkeypatch, failure, interleaved_context):
    options = pipeline.options

    def fail(*args, **kwargs):
        raise RuntimeError("transcription interrupted")

    with monkeypatch.context() as patch:
        callback = None
        if failure == "inference":
            patch.setattr(pipeline.model, "generate_segment_batched", fail)
        else:
            callback = fail
        with pytest.raises(RuntimeError, match="transcription interrupted"):
            pipeline.transcribe(np.zeros(5 * 16000, dtype=np.float32), progress_callback=callback,
                                batch_size=2, interleaved_context=interleaved_context)

    assert pipeline.tokenizer is None
    assert pipeline.options is options
    assert pipeline.previous_batch_context_tokens == []
    assert pipeline._use_interleaved_context is False
    result = pipeline.transcribe(np.zeros(5 * 16000, dtype=np.float32))
    assert result["segments"][0]["text"] == "hello"


def test_interleaved_context_keeps_streams_and_redo_scores_together(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.vad_model, "merge_chunks", lambda *args, **kwargs: [
        {"start": i, "end": i + 1} for i in range(7)])
    monkeypatch.setattr(pipeline, "preprocess", lambda audio: {
        "inputs": torch.tensor([audio["inputs"][0]])})
    calls = []

    def generate(features, tokenizer, options, previous_batch_context_tokens=None):
        ids = [int(row[0]) for row in features]
        calls.append((ids, deepcopy(previous_batch_context_tokens)))
        return {"text": [f"segment {i}, pass {len(calls)}" for i in ids],
                "avg_logprob": [-float(len(calls))] * len(ids),
                "tokens": [[i + 1] for i in ids]}

    monkeypatch.setattr(pipeline.model, "generate_segment_batched", generate)
    audio = np.repeat(np.arange(7, dtype=np.float32), 16000)
    progress = []
    result = pipeline.transcribe(audio, batch_size=3, interleaved_context=True,
                                 progress_callback=progress.append)
    assert calls == [
        ([0, 3, 5], [[], [], []]),
        ([1, 4, 6], [[1], [4], [6]]),
        ([2], [[1, 2]]),
        ([3, 5], [[1, 2, 3], [4, 5]]),
    ]
    assert [s["start"] for s in result["segments"]] == list(range(7))
    # The later retry has a lower score, so keep the first-pass text and score.
    for i in [0, 3, 5]:
        assert result["segments"][i]["text"] == f"segment {i}, pass 1"
        assert result["segments"][i]["avg_logprob"] == -1
    assert progress == sorted(progress)
    assert progress[-1] == 100
    assert pipeline.previous_batch_context_tokens == []


def test_interleaved_context_handles_no_speech(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.vad_model, "merge_chunks", lambda *args, **kwargs: [])
    result = pipeline.transcribe(np.zeros(16000, dtype=np.float32), batch_size=2,
                                 interleaved_context=True)
    assert result == {"segments": [], "language": "en"}
    assert pipeline.previous_batch_context_tokens == []


@pytest.mark.parametrize("original_text,original_score,redo_text,redo_score,accept_redo", [
    ("Ask what you can do for your country.", -0.111, "for your country.", -0.8, False),
    ("Ask what you can do for your country.", -0.111, "for your country.", -0.108, False),
    ("Ask what you can do for your country.", -0.111, "", 0.0, False),
    ("Ask what you can do for your country.", -0.111, "Ask what you can do for the country.", -0.05, True),
    ("Ask what you can do for your country.", -1.3, "for your country.", -0.108, True),
    ("", 0.0, "Ask what you can do for your country.", -0.111, True),
], ids=["lower-score", "truncated-higher-score", "empty-redo", "improved-redo",
        "uncertain-original", "empty-original"])
def test_interleaved_redo_keeps_the_better_transcription(
    pipeline, monkeypatch, original_text, original_score, redo_text, redo_score, accept_redo,
):
    monkeypatch.setattr(pipeline, "preprocess", lambda audio: {
        "inputs": torch.tensor([audio["inputs"][0]])})
    def generate(features, tokenizer, options, previous_batch_context_tokens=None):
        texts, scores = [], []
        for row, context in zip(features, previous_batch_context_tokens):
            if int(row[0]) == 4:
                texts.append(redo_text if context else original_text)
                scores.append(redo_score if context else original_score)
            else:
                texts.append("preceding speech")
                scores.append(-0.1)
        return {"text": texts, "avg_logprob": scores,
                "tokens": [list(range(len(text.split()))) for text in texts]}

    monkeypatch.setattr(pipeline.model, "generate_segment_batched", generate)
    audio = np.repeat(np.arange(5, dtype=np.float32), 16000)
    result = pipeline.transcribe(audio, batch_size=2, chunk_size=1,
                                 interleaved_context=True)
    last = result["segments"][-1]
    assert last["text"] == (redo_text if accept_redo else original_text)
    assert last["avg_logprob"] == (redo_score if accept_redo else original_score)


@pytest.mark.parametrize("prompt_length", [224, 300])
def test_initial_prompt_can_exhaust_context_budget(pipeline, monkeypatch, prompt_length):
    pipeline.options = replace(pipeline.options, initial_prompt="prompt", suppress_tokens=[7])
    pipeline.tokenizer = SimpleNamespace(encode=lambda text: list(range(prompt_length)))
    pipeline._use_interleaved_context = True
    pipeline.previous_batch_context_tokens = [[10, 11]]
    pipeline.last_segment_tokens_per_stream = [[]]
    pipeline.stream_segment_indices = [0]
    pipeline._forward({"inputs": torch.zeros((1, 1))})
    assert pipeline.previous_batch_context_tokens == [[]]


def test_generation_groups_context_lengths_without_end_of_text_padding(pipeline):
    calls = []

    def generate(encoded, prompts, **kwargs):
        ids = [int(row[0]) for row in encoded]
        calls.append((ids, prompts))
        assert len({len(prompt) for prompt in prompts}) == 1
        assert all(100 not in prompt for prompt in prompts)
        return [SimpleNamespace(sequences_ids=[[i + 1, 100]], scores=[-1.0]) for i in ids]

    model = SimpleNamespace(max_length=448, encode=lambda features: features,
                            model=SimpleNamespace(generate=generate))
    model.get_prompt = MethodType(asr.WhisperModel.get_prompt, model)
    tokenizer = SimpleNamespace(
        sot_prev=101, eot=100, sot_sequence=[102, 103], no_timestamps=104,
        tokenizer=SimpleNamespace(decode_batch=lambda tokens: [str(t[0]) for t in tokens]),
    )
    result = asr.WhisperModel.generate_segment_batched(
        model, np.arange(5).reshape(-1, 1), tokenizer, pipeline.options,
        previous_batch_context_tokens=[[], [10], [20, 21], [11], []],
    )
    assert [ids for ids, prompts in calls] == [[0, 4], [1, 3], [2]]
    assert result["text"] == ["1", "2", "3", "4", "5"]
    assert result["tokens"] == [[1], [2], [3], [4], [5]]
