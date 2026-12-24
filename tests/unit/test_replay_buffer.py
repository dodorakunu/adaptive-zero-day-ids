import numpy as np
import pytest

from src.adaptation.replay_buffer import ReplayBuffer


def test_replay_buffer_anchor_and_dynamic_ring_wraparound():
    buf = ReplayBuffer(
        capacity=10,
        input_dim=4,
        preprocessing_id="prep-001",
        anchor_ratio=0.3,
        seed=42,
    )
    assert buf.anchor_capacity == 3
    assert buf.dynamic_capacity == 7
    assert buf.is_empty

    anchors = np.arange(20, dtype=np.float32).reshape(5, 4)
    stored = buf.seed_anchor(anchors, preprocessing_id="prep-001")
    assert stored == 3
    assert buf.anchor_size == 3
    assert buf.size == 3

    # Add 10 dynamic items into capacity-7 ring -> keeps latest 7 in order
    for i in range(10):
        vec = np.full(4, float(100 + i), dtype=np.float32)
        buf.add(vec, preprocessing_id="prep-001")

    assert buf.dynamic_size == 7
    assert buf.size == 10
    assert buf.total_added == 10

    dyn = buf.dynamic_snapshot()
    assert dyn.shape == (7, 4)
    assert dyn[:, 0].tolist() == [103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0]

    # Anchors remain intact after dynamic overflow and clear_dynamic()
    anchor_before = buf.anchor_snapshot()
    buf.clear_dynamic()
    assert buf.dynamic_size == 0
    assert buf.anchor_size == 3
    np.testing.assert_array_equal(buf.anchor_snapshot(), anchor_before)


def test_replay_buffer_add_batch_and_sampling_are_deterministic():
    buf = ReplayBuffer(
        capacity=12,
        input_dim=3,
        preprocessing_id="prep-abc",
        anchor_ratio=0.25,
        seed=7,
    )
    buf.seed_anchor(np.ones((3, 3), dtype=np.float32), preprocessing_id="prep-abc")
    batch = np.arange(30, dtype=np.float32).reshape(10, 3)
    buf.add_batch(batch, preprocessing_id="prep-abc")
    assert buf.dynamic_size == 9
    assert buf.size == 12

    s1 = buf.sample(5, rng=np.random.default_rng(123))
    s2 = buf.sample(5, rng=np.random.default_rng(123))
    assert s1.shape == (5, 3)
    np.testing.assert_array_equal(s1, s2)

    # Capped when requesting more than size
    all_sampled = buf.sample(50, rng=np.random.default_rng(123))
    assert all_sampled.shape == (12, 3)


def test_replay_buffer_rejects_mismatched_preprocessing_and_invalid_values():
    buf = ReplayBuffer(capacity=8, input_dim=4, preprocessing_id="prep-v1")

    with pytest.raises(ValueError, match="Preprocessing version mismatch"):
        buf.add(np.zeros(4, dtype=np.float32), preprocessing_id="prep-v2")

    with pytest.raises(ValueError, match="non-finite"):
        buf.add(np.array([0.0, np.nan, 1.0, 2.0], dtype=np.float32), preprocessing_id="prep-v1")

    with pytest.raises(ValueError, match="width 4"):
        buf.add(np.zeros(5, dtype=np.float32), preprocessing_id="prep-v1")

    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(capacity=0, input_dim=4, preprocessing_id="prep-v1")
