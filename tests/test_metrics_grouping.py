import math

import numpy as np
import pytest

from vision_vault.evaluation.metrics import (aggregate, average_precision, evaluate_query, match_segments,
                                             mean_best_tiou, tiou)
from vision_vault.models.base import l2_normalize
from vision_vault.retrieval.grouping import group_hits, suppress_duplicates


def test_tiou_basic():
    assert tiou((0, 10), (0, 10)) == 1.0
    assert tiou((0, 10), (10, 20)) == 0.0
    assert math.isclose(tiou((0, 10), (5, 15)), 5 / 15)


def test_match_segments_one_to_one():
    gts = [("v", 0, 10)]
    preds = [("v", 0, 10), ("v", 1, 9), ("w", 0, 10)]
    assert match_segments(preds, gts, 0.5) == [0, -1, -1]  # repeated hit does not count twice


def test_average_precision():
    assert average_precision([True, False, True], 2) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([False, False], 1) == 0.0
    assert average_precision([True], 2) == 0.5  # unretrieved relevant items count


def test_mean_best_tiou_missing_is_zero():
    assert mean_best_tiou([("v", 0, 10)], [("v", 0, 10), ("x", 0, 5)], 10) == 0.5


def test_evaluate_and_aggregate_negative_and_positive():
    pos = evaluate_query("q1", "object", [("v", 10, 20)], [("v", 9, 21), ("w", 0, 5)], [("v", 15), ("w", 2)])
    neg = evaluate_query("q2", "no_match", [], [("v", 0, 2)], [("v", 1)])
    neg2 = evaluate_query("q3", "no_match", [], [], [])
    assert pos.seg["Hit@5@0.5"] == 1.0
    assert pos.vid["Hit@1"] == 1.0
    assert pos.frame["Hit@1"] == 1.0
    agg = aggregate([pos, neg, neg2])
    assert agg["false_match_rate"] == 0.5
    assert agg["positive_rejection_rate"] == 0.0


def test_l2_normalize_rows_unit_norm():
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    y = l2_normalize(x)
    assert np.allclose(y[0], [0.6, 0.8])
    assert np.all(np.isfinite(y))
    assert y.dtype == np.float32


def _hit(v, t, s, te=None):
    return {"video_id": v, "t": t, "t_start": t, "t_end": te if te is not None else t, "score": s}


def test_group_hits_merges_within_gap_and_ranks_deterministically():
    hits = [_hit("a", 10, 0.3), _hit("a", 11, 0.35), _hit("a", 20, 0.31), _hit("b", 5, 0.35)]
    segs = group_hits(hits, gap_s=3, pad_s=0.5, durations={"a": 21.0, "b": 100})
    assert [(s.video_id, s.start, s.end) for s in segs] == [("a", 9.5, 11.5), ("b", 4.5, 5.5), ("a", 19.5, 20.5)]
    assert segs[0].n_hits == 2 and segs[0].peak_t == 11


def test_group_hits_uses_dedup_coverage_and_clips_to_zero():
    segs = group_hits([_hit("a", 0.2, 0.5, te=6.0)], gap_s=1, pad_s=0.5, durations={"a": 5.0})
    assert segs[0].start == 0.0 and segs[0].end == 5.0


def test_group_hits_does_not_merge_across_large_gap():
    segs = group_hits([_hit("a", 0, 0.5), _hit("a", 10, 0.4)], gap_s=3, pad_s=0, durations={})
    assert len(segs) == 2


def test_suppress_duplicates():
    kept = suppress_duplicates([_hit("a", 1, 0.5), _hit("a", 1.5, 0.6), _hit("a", 5, 0.4)], 1.0)
    assert [(h["t"], h["score"]) for h in kept] == [(1.5, 0.6), (5, 0.4)]
