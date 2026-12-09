"""Тесты API с подменённым движком (модели и GPU не нужны)."""
import shutil
import threading

import pytest
from fastapi.testclient import TestClient

from app import config
from app.engine import SwapError
from app.jobs import JobManager
from app.main import create_app
from tests.conftest import wait_done

calls = []


def fake_processor(video, face, out, opts, progress):
    calls.append(opts)
    for i in range(1, 6):
        progress(i, 5)
    shutil.copy(video, out)
    return {"frames": 5, "frames_with_faces": 5, "seconds": 0.01, "has_audio": True}


def failing_processor(video, face, out, opts, progress):
    raise SwapError("На фото не найдено лицо")


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "")
    clients = []

    def _make(processor=fake_processor, **kw):
        mgr = JobManager(data_dir=tmp_path, processor=processor, **kw)
        c = TestClient(create_app(mgr))
        c.__enter__()
        clients.append(c)
        return c, mgr

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


def post(client, media, headers=None, **form):
    video, face = media
    data = {"consent": "true", **form}
    with open(video, "rb") as v, open(face, "rb") as f:
        return client.post("/api/swap", files={"video": ("clip.mp4", v, "video/mp4"),
                                               "face": ("face.jpg", f, "image/jpeg")},
                           data=data, headers=headers or {})


def test_index_and_health(make_client):
    c, _ = make_client()
    r = c.get("/")
    assert r.status_code == 200 and "согласие" in r.text
    h = c.get("/api/health").json()
    assert h["ok"] and h["auth_required"] is False


def test_full_flow(make_client, media):
    c, mgr = make_client()
    r = post(c, media, mode="largest", sharpen="true")
    assert r.status_code == 202, r.text
    jid = r.json()["id"]
    j = wait_done(c, jid)
    assert j["status"] == "done" and j["progress"] == 1.0
    assert calls[-1].mode == "largest" and calls[-1].sharpen and calls[-1].watermark
    res = c.get(f"/api/jobs/{jid}/result")
    assert res.status_code == 200 and res.headers["content-type"] == "video/mp4"
    assert res.content == media[0].read_bytes()
    # исходники удалены сразу после обработки
    assert not mgr.get(jid).video.exists() and not mgr.get(jid).face.exists()


def test_consent_required(make_client, media):
    c, _ = make_client()
    r = post(c, media, consent="false")
    assert r.status_code == 400 and "соглас" in r.json()["detail"]


def test_bad_mode(make_client, media):
    c, _ = make_client()
    assert post(c, media, mode="random").status_code == 400


def test_duration_limit(make_client, media, monkeypatch):
    monkeypatch.setattr(config, "MAX_DURATION_S", 0)
    c, mgr = make_client()
    r = post(c, media)
    assert r.status_code == 413
    assert list(mgr.data_dir.iterdir()) == []  # мусор не остаётся


def test_size_limit(make_client, media, monkeypatch):
    monkeypatch.setattr(config, "MAX_FACE_MB", 0)
    c, _ = make_client()
    assert post(c, media).status_code == 413


def test_error_job(make_client, media):
    c, _ = make_client(processor=failing_processor)
    jid = post(c, media).json()["id"]
    j = wait_done(c, jid)
    assert j["status"] == "error" and "лицо" in j["error"]
    assert c.get(f"/api/jobs/{jid}/result").status_code == 409


def test_unknown_job(make_client):
    c, _ = make_client()
    assert c.get("/api/jobs/nope").status_code == 404


def test_result_not_ready(make_client, media):
    gate = threading.Event()

    def slow(video, face, out, opts, progress):
        gate.wait(5)
        return fake_processor(video, face, out, opts, progress)

    c, _ = make_client(processor=slow)
    jid = post(c, media).json()["id"]
    assert c.get(f"/api/jobs/{jid}/result").status_code == 409
    gate.set()
    assert wait_done(c, jid)["status"] == "done"


def test_token_auth(make_client, media, monkeypatch):
    c, _ = make_client()
    monkeypatch.setattr(config, "API_TOKEN", "s3cret")
    assert post(c, media).status_code == 401
    assert post(c, media, headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = post(c, media, headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 202
    assert c.get(f"/api/jobs/{r.json()['id']}", headers={"X-API-Token": "s3cret"}).status_code == 200


def test_ttl_cleanup(make_client, media):
    c, mgr = make_client(ttl_s=0)
    jid = post(c, media).json()["id"]
    wait_done(c, jid)
    d = mgr.get(jid).dir
    assert mgr.cleanup_once(now=9e12) == 1
    assert not d.exists()
    assert c.get(f"/api/jobs/{jid}").status_code == 404


def test_delete(make_client, media):
    c, _ = make_client()
    jid = post(c, media).json()["id"]
    wait_done(c, jid)
    assert c.delete(f"/api/jobs/{jid}").status_code == 200
    assert c.get(f"/api/jobs/{jid}").status_code == 404


def test_queue_full(make_client, media):
    gate = threading.Event()

    def slow(video, face, out, opts, progress):
        gate.wait(5)
        return fake_processor(video, face, out, opts, progress)

    c, _ = make_client(processor=slow, max_queue=1)
    assert post(c, media).status_code == 202
    assert post(c, media).status_code == 429
    gate.set()
