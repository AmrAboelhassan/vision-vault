"""Integration tests: decode -> sample -> embed -> Chroma -> search, plus lifecycle."""

from pathlib import Path

import numpy as np
import pytest

from fakes import FAKE_SPEC, FakeRuntime
from vision_vault.config import SamplingConfig, Settings
from vision_vault.models import registry
from vision_vault.retrieval.search import SearchRequest
from vision_vault.service import ServiceError, VaultService
from vision_vault.video.decode import VideoDecodeError, iter_frames, probe

RED, BLUE, GREEN = (220, 20, 20), (20, 20, 220), (20, 200, 20)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setitem(registry.MODEL_SPECS, "fake-color", FAKE_SPEC)


@pytest.fixture
def svc(tmp_path):
    s = Settings(data_dir=tmp_path / "data", model_key="fake-color", device="cpu", batch_size=4,
                 sampling=SamplingConfig(strategy="hybrid", interval_s=1.0, min_gap_s=0.25))
    service = VaultService(s, runtime=FakeRuntime())
    yield service
    service.shutdown()


def index_sync(svc, path, name=None):
    v, created = svc.register_file(path, name or path.name, move=False, source="test")
    job = svc.enqueue_index(v["id"])
    assert svc.wait_idle(60)
    return v, svc.db.get_job(job["id"])


def test_probe_and_pts_timestamps(video_factory):
    p = video_factory(segments=[(3.0, RED)], fps=12)
    info = probe(p)
    assert info.backend == "pyav" and abs(info.duration_s - 3.0) < 0.2
    ts = [f.t for f in iter_frames(p)]
    assert len(ts) == 36
    assert abs(ts[1] - 1 / 12) < 1e-6  # fractional PTS, not integer seconds
    assert ts == sorted(ts)


def test_index_and_text_search_returns_correct_segment(svc, video_factory):
    p = video_factory(segments=[(3.0, RED), (3.0, BLUE)])
    v, job = index_sync(svc, p)
    assert job["status"] == "done", job
    gen = svc.db.active_generation(v["id"], "fake-color")
    assert gen and gen["n_vectors"] >= 6
    res = svc.search(SearchRequest(text="a blue scene", model_key="fake-color"))
    assert not res.no_match
    top = res.segments[0]
    assert top["video_id"] == v["id"]
    assert 2.4 <= top["start"] and top["end"] <= 6.01  # blue half only
    assert res.segments == sorted(res.segments, key=lambda s: -s["score"])


def test_negative_query_returns_no_match(svc, video_factory):
    index_sync(svc, video_factory(segments=[(2.0, RED)]))
    res = svc.search(SearchRequest(text="green field", model_key="fake-color"))
    assert res.no_match and res.segments == []
    assert res.best_score is not None  # transparency: best score still reported


def test_image_search(svc, video_factory):
    from PIL import Image

    index_sync(svc, video_factory(segments=[(2.0, RED), (2.0, GREEN)]))
    img = Image.new("RGB", (64, 64), GREEN)
    res = svc.search(SearchRequest(image=img, model_key="fake-color"))
    assert res.mode == "image" and res.segments and res.segments[0]["start"] >= 1.4


def test_duplicate_content_same_id_different_names(svc, video_factory, tmp_path):
    p = video_factory("a.mp4")
    copy = tmp_path / "b.mp4"
    copy.write_bytes(p.read_bytes())
    v1, c1 = svc.register_file(p, "same.mp4", move=False, source="t")
    v2, c2 = svc.register_file(copy, "other name.mp4", move=False, source="t")
    assert c1 and not c2 and v1["id"] == v2["id"]
    # same display name, different content -> different ids
    p2 = video_factory("c.mp4", segments=[(1.0, GREEN)])
    v3, _ = svc.register_file(p2, "same.mp4", move=False, source="t")
    assert v3["id"] != v1["id"]


def test_reindex_replaces_generation_without_stale_records(svc, video_factory):
    v, _ = index_sync(svc, video_factory(segments=[(2.0, RED), (2.0, BLUE)]))
    g1 = svc.db.active_generation(v["id"], "fake-color")["id"]
    sampling = SamplingConfig(strategy="fixed", interval_s=0.5, dedup=False)
    job = svc.enqueue_index(v["id"], sampling=sampling)
    assert svc.wait_idle(60)
    assert svc.db.get_job(job["id"])["status"] == "done"
    active = svc.db.active_generation(v["id"], "fake-color")
    g2 = active["id"]
    assert g1 != g2
    assert active["sampling"] == job["sampling"] == sampling.as_dict()
    assert active["n_vectors"] == 8
    assert svc.store.count_generation("fake-color", g1) > 0
    res = svc.search(SearchRequest(text="red", model_key="fake-color"))
    gids = {h["thumb"].split("/")[1] for s in res.segments for h in s["hits"]}
    assert gids == {g2}
    assert (svc.settings.thumbs_path / v["id"] / g1).exists()


def test_failed_reindex_keeps_previous_generation(svc, video_factory, monkeypatch):
    v, _ = index_sync(svc, video_factory(segments=[(2.0, RED)]))
    g1 = svc.db.active_generation(v["id"], "fake-color")["id"]
    import vision_vault.indexing.pipeline as pl

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pl, "write_thumb", boom)
    job = svc.enqueue_index(v["id"], sampling=SamplingConfig(interval_s=2, dedup=False))
    assert svc.wait_idle(60)
    j = svc.db.get_job(job["id"])
    assert j["status"] == "failed" and "disk full" in j["message"]
    assert svc.db.active_generation(v["id"], "fake-color")["id"] == g1
    assert svc.get_video(v["id"])["index"]["sampling"] == svc.settings.sampling.as_dict()
    assert svc.get_video(v["id"])["last_job"]["status"] == "failed"
    assert svc.db.get_video(v["id"])["status"] == "ready"
    assert not svc.search(SearchRequest(text="red", model_key="fake-color")).no_match


def test_delete_removes_vectors_thumbs_and_upload_only(svc, video_factory):
    src = video_factory(segments=[(2.0, RED)])
    v, _ = index_sync(svc, src)
    gid = svc.db.active_generation(v["id"], "fake-color")["id"]
    svc.delete_video(v["id"])
    assert svc.db.get_video(v["id"]) is None
    assert svc.store.count_generation("fake-color", gid) == 0
    assert not (svc.settings.uploads_path / v["id"]).exists()
    assert src.exists()  # the registered original outside the data dir is never deleted
    assert svc.search(SearchRequest(text="red", model_key="fake-color")).no_match


def test_invalid_inputs(svc, tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video at all")
    with pytest.raises(ServiceError) as e:
        svc.register_file(bad, "x.mp4", move=False, source="t")
    assert e.value.status == 422
    with pytest.raises(ServiceError):
        svc.register_file(bad, "x.exe", move=False, source="t")
    with pytest.raises(VideoDecodeError):
        probe(tmp_path / "missing.mp4")
    with pytest.raises(ValueError):
        svc.search(SearchRequest(text="   ", model_key="fake-color"))
    with pytest.raises(ValueError):
        svc.search(SearchRequest(text="red", model_key="nope"))
    with pytest.raises(ValueError):
        svc.search(SearchRequest(text="red", model_key="fake-color", t_min=5, t_max=1))


def test_time_and_video_filters(svc, video_factory):
    v1, _ = index_sync(svc, video_factory("one.mp4", segments=[(4.0, RED)]))
    v2, _ = index_sync(svc, video_factory("two.mp4", segments=[(3.0, RED), (1.0, GREEN)]))
    res = svc.search(SearchRequest(text="red", model_key="fake-color", video_ids=[v2["id"]]))
    assert {s["video_id"] for s in res.segments} == {v2["id"]}
    res = svc.search(SearchRequest(text="red", model_key="fake-color", t_min=2.0, t_max=3.0))
    for s in res.segments:
        assert all(1.0 <= h["t"] <= 3.5 for h in s["hits"])


def test_restart_recovery_marks_interrupted(tmp_path, video_factory):
    s = Settings(data_dir=tmp_path / "d", model_key="fake-color", device="cpu")
    svc1 = VaultService(s, runtime=FakeRuntime(), start_worker=False)
    v, _ = svc1.register_file(video_factory(), "a.mp4", move=False, source="t")
    job = svc1.db.new_job(v["id"], "fake-color")
    svc1.db.update_job(job["id"], status="running")
    svc1.db.set_video_status(v["id"], "indexing")
    svc1.db.new_generation(v["id"], "fake-color", {}, {}, 2)
    svc1.shutdown()
    svc2 = VaultService(s, runtime=FakeRuntime(), start_worker=False)
    assert svc2.db.get_job(job["id"])["status"] == "failed"
    assert svc2.db.get_video(v["id"])["status"] == "failed"
    assert all(g["status"] == "failed" for g in svc2.db.generations_for_video(v["id"]))
    svc2.shutdown()


def test_queued_settings_survive_restart_and_legacy_jobs_migrate(tmp_path, video_factory):
    import sqlite3

    s = Settings(data_dir=tmp_path / "data", model_key="fake-color")
    assert (s.sampling.strategy, s.sampling.interval_s, s.sampling.dedup) == ("fixed", 1.0, True)
    before = VaultService(s, runtime=FakeRuntime(), start_worker=False)
    v, _ = before.register_file(video_factory(), "a.mp4", move=False, source="test")
    legacy = before.db.new_generation(v["id"], "fake-color", {}, {}, 2)
    before.db.finish_generation(legacy, status="ready")
    before.db.publish_generation(legacy)
    before.shutdown()
    with sqlite3.connect(s.db_path) as conn:
        conn.execute("ALTER TABLE jobs DROP COLUMN sampling")
    migrated = VaultService(s, runtime=FakeRuntime(), start_worker=False)
    assert migrated.get_video(v["id"])["index"]["sampling"] == {}
    config = SamplingConfig(strategy="hybrid", interval_s=1.25, dedup=False)
    job = migrated.enqueue_index(v["id"], sampling=config)
    migrated.shutdown()
    resumed = VaultService(s, runtime=FakeRuntime())
    try:
        assert resumed.wait_idle(60)
        assert resumed.db.get_job(job["id"])["status"] == "done"
        assert resumed.get_video(v["id"])["index"]["sampling"] == config.as_dict()
    finally:
        resumed.shutdown()
    reopened = VaultService(s, runtime=FakeRuntime(), start_worker=False)
    try:
        assert reopened.get_video(v["id"])["index"]["sampling"] == config.as_dict()
    finally:
        reopened.shutdown()


def test_dedup_extends_coverage_instead_of_dropping_time(svc, video_factory):
    # static red video: dedup collapses samples but coverage must span the clip
    s = Settings(data_dir=svc.settings.data_dir.parent / "d2", model_key="fake-color", device="cpu",
                 sampling=SamplingConfig(strategy="fixed", interval_s=0.5, dedup=True, dedup_hamming=10,
                                         max_dedup_span_s=2.0))
    svc2 = VaultService(s, runtime=FakeRuntime())
    try:
        v, _ = index_sync(svc2, video_factory("static.mp4", segments=[(4.0, RED)]))
        gen = svc2.db.active_generation(v["id"], "fake-color")
        assert gen["n_vectors"] < gen["n_sampled"]
        res = svc2.search(SearchRequest(text="red", model_key="fake-color"))
        assert res.segments[0]["start"] == 0.0 and res.segments[0]["end"] >= 3.5
    finally:
        svc2.shutdown()
