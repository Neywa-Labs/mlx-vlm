# Exercise the real multipart routes and shared worker, without weights or audio I/O.
import gc
import threading
import unittest
import uuid
from dataclasses import dataclass
from tempfile import TemporaryFile
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi import HTTPException

import mlx_vlm.server as server
from mlx_vlm.server import audio, audio_speakers
from mlx_vlm.server.audio_speaker_sessions import LiveDiarization, LiveOptions
from mlx_vlm.tests.test_server import audio_client, reset_audio_runtime  # noqa: F401


@dataclass
class State:
    samples_received: int = 0
    finished: bool = False


class Model:
    def __init__(self):
        self.config = "saved-recording"
        self.calls = []
        self.fail = False

    def init_streaming_state(self):
        return State()

    def set_streaming_config(self, value):
        self.config = value

    def feed(self, pcm, state, sample_rate=16000, final=False):
        if self.fail:
            raise RuntimeError("cancelled")
        assert not state.finished
        start = state.samples_received / 16000
        state.samples_received += len(pcm)
        state.finished = final
        self.calls.append((len(pcm), start, final))
        segment = SimpleNamespace(
            start=start, end=start + (len(pcm) / 16000 if len(pcm) else 0.01), speaker=1
        )
        return SimpleNamespace(segments=[segment]), state


def request(count=16000):
    return SimpleNamespace(
        payload=SimpleNamespace(chunks=lambda check: iter([np.zeros(count)])),
        check_cancelled=lambda: None,
    )


class LiveDiarizationTests(unittest.TestCase):
    def setUp(self):
        self.sessions, self.model = LiveDiarization(), Model()

    def feed(self, key="a", offset=0, count=16000):
        return self.sessions.run(request(count), self.model, LiveOptions(key, offset))

    def test_preview_flush_does_not_finish_or_consume_the_live_state(self):
        self.feed()
        state = self.sessions.streams["a"].state
        self.assertFalse(state.finished)
        self.assertEqual(state.samples_received, 16000)
        self.feed(offset=16000)
        self.assertEqual(state.samples_received, 32000)
        self.assertFalse(state.finished)
        self.assertEqual(self.model.config, "saved-recording")

    def test_interleaved_sources_have_independent_state_and_clocks(self):
        self.feed("a")
        self.feed("b", count=32000)
        self.feed("a", offset=16000)
        self.assertIsNot(
            self.sessions.streams["a"].state, self.sessions.streams["b"].state
        )
        self.assertEqual(self.sessions.streams["b"].state.samples_received, 32000)

    def test_duplicate_and_missing_audio_fail_without_advancing(self):
        self.feed()
        for offset in [0, 32000]:
            with self.assertRaises(HTTPException) as caught:
                self.feed(offset=offset)
            self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(self.sessions.streams["a"].state.samples_received, 16000)
        self.feed(offset=16000)

    def test_failure_discards_partial_state_and_restores_model_configuration(self):
        self.feed()
        self.model.fail = True
        with self.assertRaises(RuntimeError):
            self.feed(offset=16000)
        self.assertFalse(self.sessions.streams)
        self.assertEqual(self.model.config, "saved-recording")

    def test_close_releases_only_requested_session_without_a_loaded_model(self):
        self.feed("a")
        self.feed("b")
        self.sessions.run(request(), None, LiveOptions("a", cancel=True))
        self.assertEqual(list(self.sessions.streams), ["b"])
        self.sessions.run(request(), None, LiveOptions("a", cancel=True))

    def test_model_unload_is_not_prevented_by_live_session(self):
        self.feed()
        old = self.sessions.streams["a"].model
        self.model = Model()
        gc.collect()
        self.assertIsNone(old())
        with self.assertRaises(HTTPException):
            self.feed(offset=16000)
        self.assertFalse(self.sessions.streams)

    def test_lost_session_is_never_silently_restarted_mid_recording(self):
        self.feed()
        self.sessions.streams["a"].touched -= 1801
        with self.assertRaises(HTTPException):
            self.feed(offset=16000)
        self.assertFalse(self.sessions.streams)

    def test_segment_history_is_bounded_and_preview_does_not_mutate_it(self):
        for offset in range(0, 90 * 16000, 16000):
            result = self.feed(offset=offset)
        self.assertTrue(all(s["start"] >= 30 for s in result["segments"]))
        self.assertEqual(self.sessions.streams["a"].segments[-1]["end"], 90)
        self.assertGreater(result["segments"][-1]["end"], 90)

    def test_session_limit_and_cancellation_allow_new_recording(self):
        for i in range(16):
            self.feed(str(i))
        with self.assertRaises(HTTPException) as caught:
            self.feed("new")
        self.assertEqual(caught.exception.status_code, 429)
        self.sessions.run(request(), None, LiveOptions("0", cancel=True))
        self.feed("new")


def upload(client, key=None, offset=0, count=16000, endpoint="diarizations", **fields):
    return client.post(
        f"/v1/audio/{endpoint}",
        files={"file": ("chunk.f32", np.zeros(count, dtype="<f4").tobytes())},
        data={
            "input_format": "pcm_f32le",
            "stream_id": key or str(uuid.uuid4()),
            "sample_offset": str(offset),
            **fields,
        },
    )


def test_live_endpoint_preserves_clock_and_config_on_shared_worker(
    audio_client, monkeypatch
):
    model, threads = Model(), []
    original_feed = model.feed

    def feed(*args, **kwargs):
        threads.append(threading.get_ident())
        return original_feed(*args, **kwargs)

    model.feed = feed
    loader = Mock(return_value=(model, None, None))
    monkeypatch.setattr(server, "get_cached_model", loader)
    key, second = str(uuid.uuid4()), str(uuid.uuid4())
    for session, offset in ((key, 0), (second, 0), (key, 16000)):
        response = upload(
            audio_client, session, offset, model="compatible-model", revision="test"
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["stream_id"] == session
        assert result["processed_until"] == (offset + 16000) / 16000
        assert result["model"] == "compatible-model"
        assert result["revision"] == "test"
        assert model.config == "saved-recording"
    assert len(set(threads)) == 1 and threads[0] != threading.get_ident()
    assert upload(audio_client, key, 0).status_code == 409
    assert upload(audio_client, key, 48000).status_code == 409
    assert upload(audio_client, key, 32000).status_code == 200
    worker = server.runtime.audio_queue
    worker.stop_and_join()
    assert not worker.speaker_sessions.streams


def test_live_cancel_does_not_load_model_and_is_idempotent(audio_client, monkeypatch):
    model = Model()
    loader = Mock(return_value=(model, None, None))
    monkeypatch.setattr(server, "get_cached_model", loader)
    key, other = str(uuid.uuid4()), str(uuid.uuid4())
    assert upload(audio_client, key).status_code == 200
    assert upload(audio_client, other).status_code == 200
    loader.reset_mock()
    for _ in range(2):
        response = upload(audio_client, key, count=512, stream_cancel="true")
        assert response.status_code == 200
        assert response.json()["segments"] == []
    loader.assert_not_called()
    assert list(server.runtime.audio_queue.speaker_sessions.streams) == [other]


@pytest.mark.parametrize(
    "fields,count,endpoint",
    [
        ({"stream_id": "invalid"}, 512, "diarizations"),
        ({"sample_offset": "-1"}, 512, "diarizations"),
        ({"sample_offset": "0.5"}, 512, "diarizations"),
        ({"sample_offset": str(8 * 3600 * 16000)}, 512, "diarizations"),
        ({"stream_cancel": "yes"}, 512, "diarizations"),
        ({}, 60 * 16000 + 1, "diarizations"),
        ({}, 512, "speaker_embeddings"),
    ],
)
def test_invalid_live_fields_fail_before_loading(
    audio_client, monkeypatch, fields, count, endpoint
):
    loader = Mock(side_effect=AssertionError("must not load invalid request"))
    monkeypatch.setattr(server, "get_cached_model", loader)
    assert (
        upload(audio_client, count=count, endpoint=endpoint, **fields).status_code
        == 400
    )
    loader.assert_not_called()


def test_live_options_without_session_or_on_combined_transcription_are_rejected(
    audio_client,
):
    for endpoint, fields in [
        ("diarizations", {"sample_offset": "1"}),
        (
            "transcriptions",
            {
                "model": "asr",
                "response_format": "diarized_json",
                "stream_id": str(uuid.uuid4()),
            },
        ),
    ]:
        response = audio_client.post(
            f"/v1/audio/{endpoint}",
            files={"file": ("chunk.f32", b"\0" * 2048)},
            data={"input_format": "pcm_f32le", **fields},
        )
        assert response.status_code == 400, response.text


def test_unsupported_live_model_and_reload_do_not_reset_identity(
    audio_client, monkeypatch
):
    monkeypatch.setattr(
        server, "get_cached_model", lambda *a, **k: (object(), None, None)
    )
    assert upload(audio_client).status_code == 400
    models = [Model()]
    monkeypatch.setattr(
        server, "get_cached_model", lambda *a, **k: (models[0], None, None)
    )
    key = str(uuid.uuid4())
    assert upload(audio_client, key).status_code == 200
    models[0] = Model()
    assert upload(audio_client, key, 16000).status_code == 409
    assert not server.runtime.audio_queue.speaker_sessions.streams


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.usefixtures("reset_audio_runtime")
def test_cancelled_live_job_discards_session_and_closes_upload(monkeypatch, queued):
    entered, release = threading.Event(), threading.Event()
    model = Model()
    monkeypatch.setattr(audio, "get_cached_model", lambda *a, **k: (model, None, None))
    worker = audio._get_audio_queue()
    key = str(uuid.uuid4())
    worker.speaker_sessions.run(request(), model, LiveOptions(key))
    original_feed = model.feed

    def block(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        if not queued:
            return original_feed(*args, **kwargs)

    monkeypatch.setattr(audio, "_run_tts_request", block)
    if not queued:
        monkeypatch.setattr(model, "feed", block)
    with TemporaryFile() as pcm:
        pcm.write(np.zeros(16000, dtype="<f4").tobytes())
        try:
            if queued:
                worker.submit(kind="tts", model_name="test", payload=None)
                assert entered.wait(5)
            handle = worker.submit(
                kind="diarization",
                model_name="test",
                payload=audio_speakers.SpeakerTaskPayload(
                    pcm, 16000, None, live_options=LiveOptions(key, 16000)
                ),
            )
            assert entered.wait(5)
            handle.cancel()
        finally:
            release.set()
            # A barrier request verifies cleanup before worker shutdown clears all state.
            with TemporaryFile() as barrier:
                barrier.write(b"\0" * 2048)
                following = worker.submit(
                    kind="diarization",
                    model_name="test",
                    payload=audio_speakers.SpeakerTaskPayload(
                        barrier,
                        512,
                        None,
                        live_options=LiveOptions(str(uuid.uuid4()), cancel=True),
                    ),
                )
                assert following.ready_event.wait(5)
                assert not worker.speaker_sessions.streams
                worker.stop_and_join()
        assert pcm.closed
