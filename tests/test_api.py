import io
import json
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fakes import FAKE_SPEC, FakeRuntime
from vision_vault.api.app import create_app
from vision_vault.config import SamplingConfig, Settings
from vision_vault.models import registry
from vision_vault.service import VaultService

RED, BLUE = (220, 20, 20), (20, 20, 220)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setitem(registry.MODEL_SPECS, "fake-color", FAKE_SPEC)
    s = Settings(data_dir=tmp_path / "data", model_key="fake-color", device="cpu",
                 sampling=SamplingConfig(strategy="hybrid", interval_s=1.0))
    svc = VaultService(s, runtime=FakeRuntime())
    svc.runtime.get("fake-color")
    with TestClient(create_app(service=svc)) as c:
        c.svc = svc
        yield c
    svc.shutdown()


def upload(client, path, name="clip.mp4"):
    with open(path, "rb") as fh:
        return client.post("/api/videos", files={"file": (name, fh, "video/mp4")}, data={"auto_index": "true"})


def wait_job(client, jid, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "failed", "cancelled"):
            return j
        time.sleep(0.1)
    raise AssertionError("job timeout")


def test_health_ready_models(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/ready").status_code == 200
    m = client.get("/api/models").json()
    assert m["default"] == "fake-color" and "not a probability" in m["score"]


def test_full_upload_index_search_stream_delete(client, video_factory):
    r = upload(client, video_factory(segments=[(2.0, RED), (2.0, BLUE)]))
    assert r.status_code == 201, r.text
    body = r.json()
    vid = body["video"]["id"]
    assert "stored_path" not in body["video"]  # no server paths exposed
    j = wait_job(client, body["job"]["id"])
    assert j["status"] == "done" and j["progress"] == 1.0
    v = client.get(f"/api/videos/{vid}").json()
    assert v["searchable"] and v["index"]["n_vectors"] > 0 and v["browser_playable"]

    s = client.post("/api/search/text", json={"query": "blue"}).json()
    assert not s["no_match"] and s["segments"][0]["video_id"] == vid
    seg = s["segments"][0]
    assert seg["start"] < seg["end"] <= v["duration_s"] + 1e-6 and seg["filename"] == "clip.mp4"
    assert "not a probability" in s["score_semantics"]
    assert client.get(f"/api/thumbs/{seg['thumb']}").status_code == 200
    assert client.get(f"/api/videos/{vid}/poster").status_code == 200

    # HTTP range playback
    r = client.get(f"/api/videos/{vid}/stream", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), RED).save(buf, "PNG")
    s = client.post("/api/search/image", files={"file": ("ref.png", buf.getvalue(), "image/png")},
                    data={"max_results": "5"}).json()
    assert s["mode"] == "image" and s["segments"] and s["segments"][0]["start"] < 2.5

    a = client.get("/api/analytics").json()
    assert a["library"]["indexed"] == 1 and a["search"]["count"] == 2

    assert client.delete(f"/api/videos/{vid}").status_code == 200
    assert client.get(f"/api/videos/{vid}").status_code == 404
    assert client.post("/api/search/text", json={"query": "blue"}).json()["no_match"]


def test_duplicate_upload_is_not_reindexed(client, video_factory):
    p = video_factory()
    b1 = upload(client, p, "a.mp4").json()
    wait_job(client, b1["job"]["id"])
    b2 = upload(client, p, "renamed.mp4").json()
    assert b2["created"] is False and b2["video"]["id"] == b1["video"]["id"] and b2["job"] is None


def test_reindex_endpoint(client, video_factory):
    b = upload(client, video_factory()).json()
    wait_job(client, b["job"]["id"])
    r = client.post(f"/api/videos/{b['video']['id']}/index")
    assert r.status_code == 202
    assert wait_job(client, r.json()["id"])["status"] == "done"


def test_upload_applies_settings_and_reindex_changes_them(client, video_factory):
    settings = {"strategy": "fixed", "interval_s": 0.5, "dedup": False}
    raw = video_factory(segments=[(4, RED)]).read_bytes()
    r = client.post("/api/videos", files={"file": ("test.mp4", raw, "video/mp4")},
                    data={"sampling": json.dumps(settings)})
    assert r.status_code == 201, r.text
    job = wait_job(client, r.json()["job"]["id"])
    assert job["status"] == "done" and settings.items() <= job["sampling"].items()
    vid = r.json()["video"]["id"]
    before = client.get(f"/api/videos/{vid}").json()["index"]
    assert before["n_vectors"] == 8
    settings.update(strategy="hybrid", interval_s=1.25, dedup=True)
    r = client.post(f"/api/videos/{vid}/index", json={"sampling": settings})
    assert wait_job(client, r.json()["id"])["status"] == "done"
    after = client.get(f"/api/videos/{vid}").json()["index"]
    assert settings.items() <= after["sampling"].items()
    assert after["n_vectors"] < before["n_vectors"]


@pytest.mark.parametrize("override", [{"strategy": "adaptive"}, {"interval_s": 0.1}, {"interval_s": 11},
                                      {"dedup": "false"}, {"dedup_hamming": 20}])
def test_invalid_sampling_rejects_upload_before_registration(client, video_factory, override):
    settings = {"strategy": "fixed", "interval_s": 1, "dedup": True} | override
    raw = video_factory().read_bytes()
    r = client.post("/api/videos", files={"file": ("test.mp4", raw, "video/mp4")},
                    data={"sampling": json.dumps(settings)})
    assert r.status_code == 422 and "indexing settings" in r.json()["detail"]
    assert client.get("/api/videos").json()["videos"] == []
    r = client.post("/api/videos/vid_0123456789abcdef/index", json={"sampling": settings})
    assert r.status_code == 422


def test_rejects_bad_inputs_and_traversal(client, tmp_path):
    r = client.post("/api/videos", files={"file": ("evil.exe", b"MZ....", "application/octet-stream")})
    assert r.status_code == 400
    r = client.post("/api/videos", files={"file": ("bad.mp4", b"garbage", "video/mp4")})
    assert r.status_code == 422
    r = client.post("/api/videos", files={"file": ("empty.mp4", b"", "video/mp4")})
    assert r.status_code == 422
    assert client.post("/api/search/text", json={"query": ""}).status_code == 422
    assert client.post("/api/search/text", json={"query": "x", "threshold": 3}).status_code == 422
    assert client.post("/api/search/text", json={"query": "x", "video_ids": ["../../etc"]}).status_code == 404
    assert client.get("/api/videos/..%2F..%2Fwindows/stream").status_code == 404
    assert client.get("/api/thumbs/vid_0000000000000000/gen_0000000000000000/..%2F..%2Fx.jpg").status_code == 404
    assert client.get("/api/videos/vid_0123456789abcdef").status_code == 404
    r = client.post("/api/search/image", files={"file": ("x.png", b"notanimage", "image/png")})
    assert r.status_code == 422
    r = client.post("/api/search/image", files={"file": ("x.svg", b"<svg/>", "image/svg+xml")})
    assert r.status_code == 415


def test_search_on_empty_library_is_no_match(client):
    s = client.post("/api/search/text", json={"query": "red"}).json()
    assert s["no_match"] and s["searched_videos"] == 0
    assert s["policy"] == "strict" and s["threshold"] is not None
    r = client.post("/api/search/text", json={"query": "red", "policy": "ranked"})
    assert r.status_code == 200
    assert r.json()["no_match"] and r.json()["threshold"] is None
    assert client.post("/api/search/text", json={"query": "red", "policy": "invalid"}).status_code == 422
