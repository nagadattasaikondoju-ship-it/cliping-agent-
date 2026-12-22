"""Parallel jobs, cloud GPU transcription, editing on the public studio, titles."""

import json
import threading
import time
import wave

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from clipagent import transcribe as tr  # noqa: E402
from clipagent.config import Settings  # noqa: E402
from clipagent.highlights import short_title  # noqa: E402
from clipagent.web.jobs import JobStore, Workers, new_clip_dict  # noqa: E402
from clipagent.web.server import Features, PublicLimits, create_app  # noqa: E402
from tests.conftest import make_transcript  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("CLIPAGENT_WEB_TOKEN", "CLIPAGENT_LINKS", "CLIPAGENT_EDITING", "CLIPAGENT_WORKERS"):
        monkeypatch.delenv(name, raising=False)
    yield
    tr.use_remote(None)


def _until(cond, timeout=10):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


# ---------------------------------------------------------------- parallel jobs
class _FakeWorkers(Workers):
    """Real queues and threads; the work itself just waits on an event."""

    def __init__(self, *a, **kw):
        self.started, self.release = [], threading.Event()
        super().__init__(*a, **kw)

    def _do_process(self, job_id):
        self.started.append(job_id)
        self.release.wait(10)

    def _do_render(self, job_id, clip_id):
        self.started.append(clip_id)


def test_jobs_run_side_by_side_up_to_the_limit(tmp_path):
    w = _FakeWorkers(JobStore(tmp_path), parallel=2)
    for name in ("a", "b", "c"):
        w.process(name)
    _until(lambda: len(w.started) == 2)
    time.sleep(0.1)
    assert sorted(w.started) == ["a", "b"]  # the third waits for a free slot
    w.release.set()
    _until(lambda: len(w.started) == 3)


def test_a_rerender_does_not_wait_for_long_jobs(tmp_path):
    store = JobStore(tmp_path)
    job = _job_with_clips(store)
    w = _FakeWorkers(store, parallel=1)
    w.process("long")
    _until(lambda: w.started == ["long"])
    w.render(job["id"], "c0")
    _until(lambda: "c0" in w.started)
    w.release.set()


def test_worker_count_comes_from_the_environment(tmp_path, monkeypatch):
    assert Workers(JobStore(tmp_path)).parallel == 1
    monkeypatch.setenv("CLIPAGENT_WORKERS", "3")
    assert Workers(JobStore(tmp_path)).parallel == 3


# ---------------------------------------------------------------- restarts
def _job_with_clips(store, n=1, status="done", owner="", **clip):
    job = store.create("x", "talk.mp4", {}, owner=owner)
    clips = [new_clip_dict(i * 20, i * 20 + 10, f"clip {i}", "hello") | {"id": f"c{i}", "status": "done"} | clip
             for i in range(n)]
    store.manifest_path(job["id"]).write_text(json.dumps({"video": None, "duration": 600, "clips": clips}))
    (store.dir(job["id"]) / ".work" / "transcript.json").write_text(json.dumps(make_transcript().to_dict()))
    return store.update(job["id"], status=status)


def test_restart_retries_an_interrupted_job_once(tmp_path):
    store = JobStore(tmp_path)
    job = store.create("x", "x", {})
    store.update(job["id"], status="running")
    assert store.recover() == [("process", job["id"])]
    assert store.get(job["id"])["status"] == "queued"
    store.update(job["id"], status="running")  # interrupted again: something is wrong with it
    assert store.recover() == []
    assert store.get(job["id"])["status"] == "error"


def test_restart_resumes_unfinished_rerenders(tmp_path):
    store = JobStore(tmp_path)
    job = _job_with_clips(store, status="done")
    store.edit_manifest(job["id"], lambda m: m["clips"][0].update(status="rendering"))
    assert store.recover() == [("render", job["id"], "c0")]


# ---------------------------------------------------------------- cloud transcription
@pytest.fixture
def wav(tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1), wf.setsampwidth(2), wf.setframerate(16000)
        wf.writeframes(b"\0\0" * 1600)
    return path


def test_remote_transcription_is_used_when_configured(wav):
    seen = {}

    def remote(audio, language):
        seen.update(audio=audio, language=language)
        return make_transcript(["Hello there."]).to_dict()

    tr.use_remote(remote)
    out = tr.transcribe(wav, Settings(language="te"), log=lambda *_: None)
    assert [w.text for w in out.words] == ["Hello", "there."]
    assert seen == {"audio": wav.read_bytes(), "language": "te"}


def test_remote_failure_falls_back_to_this_machine(wav, monkeypatch):
    def broken(audio, language):
        raise ConnectionError("no GPU free")

    logs = []
    monkeypatch.setattr(tr, "transcribe_local", lambda *a, **k: make_transcript(["Local."]))
    tr.use_remote(broken)
    out = tr.transcribe(wav, Settings(), log=logs.append)
    assert out.words[0].text == "Local." and any("no GPU free" in line for line in logs)


def test_studio_reports_cloud_gpu(tmp_path):
    app = create_app(tmp_path, start_workers=False)
    assert TestClient(app).get("/api/config").json()["cloud_gpu"] is False
    tr.use_remote(lambda audio, language: {})
    c = TestClient(create_app(tmp_path, start_workers=False))
    assert c.get("/api/config").json()["cloud_gpu"] is True
    gpu = next(x for x in c.get("/api/status").json()["checks"] if x["name"] == "GPU")
    assert gpu["status"] == "ok"


# ---------------------------------------------------------------- editing
def _public(tmp_path, **kw):
    """A public studio plus a visitor who owns one finished project."""
    c = TestClient(create_app(tmp_path, start_workers=False, limits=PublicLimits(enabled=True, **kw)))
    c.get("/api/config")
    return c, c.app.state.store, c.cookies["clipagent_visitor"]


def test_public_visitors_can_edit_their_own_clips(tmp_path):
    c, store, me = _public(tmp_path)
    assert c.get("/api/config").json()["features"]["editing"] is True
    job = _job_with_clips(store, owner=me)
    url = f"/api/jobs/{job['id']}/clips/c0"
    assert c.patch(url, json={"title": "Mine"}).json()["title"] == "Mine"
    assert TestClient(c.app).patch(url, json={"title": "Stolen"}).status_code == 404


def test_public_studio_caps_clips_per_project(tmp_path):
    c, store, me = _public(tmp_path, max_project_clips=2)
    job = _job_with_clips(store, n=1, owner=me)
    url = f"/api/jobs/{job['id']}/clips"
    assert c.post(url, json={"start": 1, "end": 12}).status_code == 200
    r = c.post(url, json={"start": 1, "end": 12})
    assert r.status_code == 429 and "2 clips" in r.json()["detail"]


def test_public_studio_caps_waiting_rerenders(tmp_path):
    c, store, me = _public(tmp_path, max_pending_renders=1)
    a, b = _job_with_clips(store, owner=me), _job_with_clips(store, n=2, owner=me)
    store.edit_manifest(a["id"], lambda m: m["clips"][0].update(status="queued"))
    for r in (c.patch(f"/api/jobs/{b['id']}/clips/c0", json={"title": "New"}),
              c.post(f"/api/jobs/{b['id']}/clips/c0/render"),
              c.post(f"/api/jobs/{b['id']}/clips", json={"start": 1, "end": 12})):
        assert r.status_code == 429, r.text
    assert store.manifest(b["id"])["clips"][0]["title"] == "clip 0"  # refused edits change nothing
    # Text that isn't drawn on the video doesn't need a render, so it still saves.
    assert c.patch(f"/api/jobs/{b['id']}/clips/c0", json={"description": "d"}).status_code == 200


def test_clips_cannot_change_while_the_project_is_processing(tmp_path):
    c = TestClient(create_app(tmp_path, start_workers=False))
    store = c.app.state.store
    job = _job_with_clips(store, status="running")
    base = f"/api/jobs/{job['id']}/clips"
    for r in (c.patch(f"{base}/c0", json={"title": "x"}), c.post(base, json={"start": 1, "end": 12}),
              c.delete(f"{base}/c0"), c.post(f"{base}/c0/render")):
        assert r.status_code == 409, r.text
    assert store.manifest(job["id"])["clips"][0]["title"] == "clip 0"


def test_editing_can_still_be_switched_off(monkeypatch):
    monkeypatch.setenv("CLIPAGENT_EDITING", "0")
    assert Features.from_env(public=True).editing is False


# ---------------------------------------------------------------- titles without an AI key
@pytest.mark.parametrize("text,title", [
    # The first is what a real run produced: "One month later? Bigger than before. Here's"
    ("One month later? Bigger than before. Here's what happened next to all of us.",
     "One month later? Bigger than before."),
    ("Why do most startups fail in their first year? The reason is simple.",
     "Why do most startups fail in their first year?"),
    ("I lost a million dollars learning this lesson and it was terrible for me.",
     "I lost a million dollars learning this lesson"),
    ("If you want to survive, you need to talk to users every single day.",
     "If you want to survive"),
    ("Here's what nobody tells you about that, playing it safe doesn't protect a brand.",
     "Here's what nobody tells you about that"),
    ("Would you rather, this clip ended a career for three weeks, one line, millions of followers.",
     "Would you rather, this clip ended a career"),
    ("Would you rather? This clip ended a career for three weeks, one line, millions of followers.",
     "Would you rather? This clip ended a career"),
    ("Hello", "Hello"),
    ("", ""),
])
def test_short_title_never_stops_mid_thought(text, title):
    assert short_title(text) == title


# ---------------------------------------------------------------- shared caches
def test_cache_files_appear_only_when_complete(tmp_path):
    from clipagent.env import write_atomic

    out = tmp_path / "x.png"

    def half_way(tmp):
        tmp.write_bytes(b"half")
        assert not out.exists()
        raise RuntimeError("download died")

    with pytest.raises(RuntimeError):
        write_atomic(out, half_way)
    assert list(tmp_path.iterdir()) == []
    write_atomic(out, lambda tmp: tmp.write_bytes(b"whole"))
    assert out.read_bytes() == b"whole" and list(tmp_path.iterdir()) == [out]


def test_a_new_clip_keeps_its_style_and_caption(tmp_path):
    c = TestClient(create_app(tmp_path, start_workers=False))
    job = _job_with_clips(c.app.state.store)
    clip = c.post(f"/api/jobs/{job['id']}/clips", json={
        "start": 1, "end": 12, "title": "T", "description": "d", "hashtags": ["#a"],
        "options": {"layout": "blur", "hacker": 1}}).json()
    assert clip["options"] == {"layout": "blur"}
    assert clip["description"] == "d" and clip["hashtags"] == ["a"]


# ---------------------------------------------------------------- fast transcription without a GPU
def test_local_transcription_runs_in_batches(wav, monkeypatch):
    import types

    import faster_whisper

    seen = {}

    class Batched:
        def __init__(self, model):
            pass

        def transcribe(self, audio, **kw):
            seen.update(kw)
            word = types.SimpleNamespace(word=" Hi.", start=0.0, end=0.5)
            return [types.SimpleNamespace(words=[word])], types.SimpleNamespace(language="en")

    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda *a, **k: object())
    monkeypatch.setattr(faster_whisper, "BatchedInferencePipeline", Batched)
    out = tr.transcribe(wav, Settings(), log=lambda *_: None)
    assert [w.text for w in out.words] == ["Hi."]
    assert seen["batch_size"] > 1 and seen["word_timestamps"] is True
