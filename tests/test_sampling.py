import numpy as np
import pytest

from vision_vault.video.sampling import (FrameSampler, TemporalDeduplicator, change_score, hamming, phash,
                                         small_gray_and_hist)


def run(sampler, ts, frames=None):
    kept = []
    for i, t in enumerate(ts):
        sig = None
        if frames is not None and sampler.wants_signal(t):
            sig = small_gray_and_hist(frames[i])
        if sampler.offer(t, sig):
            kept.append(t)
    return kept


def test_fixed_sampling_uses_pts_not_frame_count():
    # 30 fps for 3 s
    ts = [i / 30 for i in range(90)]
    kept = run(FrameSampler("fixed", 1.0), ts)
    assert [round(t, 3) for t in kept] == [0.0, 1.0, 2.0]


def test_fixed_sampling_variable_frame_rate():
    # VFR: 10 fps then 50 fps; fixed 0.5 s grid must still produce ~0.5 s spacing
    ts = [i * 0.1 for i in range(20)] + [2.0 + i * 0.02 for i in range(100)]
    kept = run(FrameSampler("fixed", 0.5), ts)
    gaps = np.diff(kept)
    assert len(kept) == 8
    assert np.all(gaps < 0.55) and np.all(gaps > 0.45)


def test_fixed_sampling_preserves_fractional_timestamps():
    ts = [0.0417 * i for i in range(100)]  # 23.976-ish fps
    kept = run(FrameSampler("fixed", 1.0), ts)
    assert any(abs(t - round(t)) > 1e-3 for t in kept)  # not truncated to integers


def _solid(rgb):
    img = np.zeros((72, 128, 3), np.uint8)
    img[:] = rgb
    return img


def test_hybrid_adds_samples_on_visual_change_and_keeps_periodic_floor():
    ts = [i / 10 for i in range(60)]  # 6 s at 10 fps
    frames = [_solid((200, 30, 30)) if t < 3.05 else _solid((30, 30, 200)) for t in ts]
    kept = run(FrameSampler("hybrid", 2.0, min_gap_s=0.5, change_threshold=0.35, analysis_fps=10), ts, frames)
    assert kept[0] == 0.0
    assert any(3.0 < t < 3.3 for t in kept)  # change detected right after the cut
    assert all(b - a <= 2.0 + 1e-6 for a, b in zip(kept, kept[1:]))  # periodic floor


def test_hybrid_static_video_equals_periodic():
    ts = [i / 10 for i in range(50)]
    frames = [_solid((100, 100, 100)) for _ in ts]
    kept = run(FrameSampler("hybrid", 1.0, analysis_fps=10), ts, frames)
    assert [round(t, 2) for t in kept] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_change_score_identical_is_zero():
    a = small_gray_and_hist(_solid((10, 120, 50)))
    assert change_score(a, a) == pytest.approx(0.0, abs=1e-6)


def test_phash_near_duplicates_and_distinct():
    rng = np.random.default_rng(0)
    base = (rng.random((90, 160, 3)) * 255).astype(np.uint8)
    base = np.repeat(np.repeat(base[::10, ::10], 10, 0), 10, 1)[:90, :160]
    noisy = np.clip(base.astype(int) + rng.integers(-4, 5, base.shape), 0, 255).astype(np.uint8)
    other = np.ascontiguousarray(base[:, ::-1])
    assert hamming(phash(base), phash(noisy)) <= 4
    assert hamming(phash(base), phash(other)) > 10


def test_dedup_respects_max_span_and_anchor():
    d = TemporalDeduplicator(max_hamming=4, max_span_s=2.0)
    assert d.is_duplicate(0.0, 0b1010) is False
    assert d.is_duplicate(1.0, 0b1011) is True
    assert d.is_duplicate(2.0, 0b1010) is True
    assert d.is_duplicate(2.5, 0b1010) is False  # span exceeded -> new anchor
    d2 = TemporalDeduplicator(enabled=False)
    assert d2.is_duplicate(0, 1) is False and d2.is_duplicate(0.1, 1) is False


def test_invalid_sampler_args():
    with pytest.raises(ValueError):
        FrameSampler("bogus", 1.0)
    with pytest.raises(ValueError):
        FrameSampler("fixed", 0)
