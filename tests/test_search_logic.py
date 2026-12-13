"""Unit tests for threshold selection, hysteresis grouping and on-device preprocessing."""

import numpy as np
import pytest
from PIL import Image

from vision_vault.config import RetrievalConfig
from vision_vault.models.base import ModelSpec
from vision_vault.models.registry import MODEL_SPECS
from vision_vault.retrieval.search import SearchRequest, search


class StubEncoder:
    def encode_texts(self, texts):
        return np.ones((len(texts), 2), np.float32) / np.sqrt(2)

    def encode_images(self, images):
        return np.ones((len(images), 2), np.float32) / np.sqrt(2)


class StubDB:
    def active_generations(self, model_key, video_ids):
        return [{"id": "g1", "video_id": "v1", "duration_s": 100.0}]


class StubStore:
    def __init__(self, scores):
        self.scores = scores  # {t: score}

    def query(self, model_key, q, generation_ids, n, t_min=None, t_max=None):
        return [{"video_id": "v1", "generation_id": "g1", "t": t, "t_start": t, "t_end": t, "score": s,
                 "thumb": None} for t, s in sorted(self.scores.items(), key=lambda kv: -kv[1])]


CFG = RetrievalConfig(group_gap_s=1.5, segment_pad_s=0.0)


def run(scores, thr, margin=0.0, **kw):
    req = SearchRequest(text=kw.pop("text", "x"), image=kw.pop("image", None), model_key="stub", **kw)
    return search(req, encoder=StubEncoder(), store=StubStore(scores), db=StubDB(), cfg=CFG,
                  default_threshold=thr, extend_margin=margin)


def test_hysteresis_extends_through_near_threshold_frames():
    scores = {10: 0.30, 11: 0.27, 12: 0.27, 13: 0.10, 40: 0.27, 41: 0.26}
    plain = run(scores, 0.29)
    assert [(round(s["start"]), round(s["end"])) for s in plain.segments] == [(10, 10)]
    hyst = run(scores, 0.29, margin=0.03)
    # extends 10 -> 12, but the 40-41 run has no frame above the threshold and is not returned
    assert [(round(s["start"]), round(s["end"])) for s in hyst.segments] == [(10, 12)]
    assert hyst.n_accepted_frames == 1


def test_no_match_when_nothing_reaches_threshold():
    res = run({5: 0.2, 6: 0.21}, 0.29, margin=0.1)
    assert res.no_match and res.segments == [] and res.best_score == pytest.approx(0.21)


def test_per_mode_threshold_dict_and_override():
    thr = {"text": 0.5, "image": 0.9}
    scores = {1: 0.7}
    assert not run(scores, thr).no_match  # text: 0.7 >= 0.5
    img = Image.new("RGB", (8, 8))
    res = run(scores, thr, text=None, image=img)
    assert res.mode == "image" and res.no_match and res.threshold == 0.9
    assert not run(scores, thr, text=None, image=img, threshold=0.6).no_match  # explicit override wins


def test_ranked_returns_weak_segments_without_accepting_them():
    res = run({t: 0.2 for t in range(31)}, 0.9, policy="ranked")
    assert res.policy == "ranked" and not res.no_match and res.threshold is None
    assert res.n_accepted_frames == 0
    assert len(res.segments) == 3
    assert all(s["end"] - s["start"] <= 12 for s in res.segments)
    assert run({}, 0.9, policy="ranked").no_match
    with pytest.raises(ValueError, match="strict"):
        run({0: 0.2}, 0.9, policy="ranked", threshold=0.2)


def test_ranked_search_reserves_candidates_for_short_video():
    class DB:
        def active_generations(self, model_key, video_ids):
            assert video_ids == ["long", "short"]
            return [{"id": vid, "video_id": vid, "duration_s": 100} for vid in video_ids]

    class Store:
        def query(self, model_key, q, generation_ids, n, t_min, t_max):
            assert (t_min, t_max) == (5, 90)
            assert n == 30
            vid, = generation_ids
            ts = [10, 20, 30] if vid == "long" else [10]
            return [{"video_id": vid, "t": t, "t_start": t, "t_end": t,
                     "score": 0.9 - t / 100 if vid == "long" else 0.2} for t in ts]

    req = SearchRequest(text="scene", model_key="stub", video_ids=["long", "short"], policy="ranked",
                        t_min=5, t_max=90, max_results=3)
    res = search(req, encoder=StubEncoder(), store=Store(), db=DB(), cfg=CFG, default_threshold=0.99)
    assert [s["video_id"] for s in res.segments] == ["long", "short", "long"]
    assert res.n_candidates == 4
    res = search(req, encoder=StubEncoder(), store=Store(), db=DB(), cfg=CFG, default_threshold=0.65)
    assert [s["video_id"] for s in res.segments] == ["long", "long", "short"]


def test_registry_specs_threshold_for():
    for spec in MODEL_SPECS.values():
        assert -1 < spec.default_threshold < 1
        assert spec.threshold_for("text") == spec.default_threshold
        assert spec.threshold_for("image") >= spec.default_threshold  # image-image cosines run higher
        assert 0 <= spec.extend_margin < 0.2
    s = ModelSpec(key="k", family="f", checkpoint="c", pretrained=None, revision=None, license="l",
                  default_threshold=0.3)
    assert s.threshold_for("image") == 0.3


def test_gpu_preprocess_matches_pil_reference():
    torch = pytest.importorskip("torch")
    from vision_vault.models.preprocess import PreprocSpec, gpu_preprocess

    rng = np.random.default_rng(0)
    # smooth image so interpolation-kernel differences stay small
    base = rng.integers(0, 255, (12, 20, 3)).astype(np.uint8)
    arr = np.asarray(Image.fromarray(base).resize((320, 180), Image.BILINEAR))
    spec = PreprocSpec(size=224, mode="squash", mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    x = gpu_preprocess([arr], spec, "cpu", torch.float32)[0].numpy()
    ref = np.asarray(Image.fromarray(arr).resize((224, 224), Image.BICUBIC), np.float32) / 255.0
    ref = (ref - 0.5) / 0.5
    assert x.shape == (3, 224, 224)
    assert np.abs(x - ref.transpose(2, 0, 1)).mean() < 0.02

    crop = PreprocSpec(size=224, mode="short_side_crop", mean=(0, 0, 0), std=(1, 1, 1))
    y = gpu_preprocess([arr], crop, "cpu", torch.float32)
    assert y.shape == (1, 3, 224, 224) and float(y.min()) >= 0 and float(y.max()) <= 1
