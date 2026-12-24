
import numpy as np
import pytest

from src.threshold.score_buffer import ScoreBuffer


@pytest.fixture
def buffer():
    return ScoreBuffer(capacity=3)


def test_initial_state(buffer):

    assert buffer.capacity == 3
    assert buffer.size == 0
    assert len(buffer) == 0
    assert buffer.is_empty is True
    assert buffer.is_full is False
    assert buffer.fill_ratio == 0.0
    assert buffer.total_added == 0
    assert buffer.total_evicted == 0


def test_append_scores(buffer):

    buffer.append(0.01)
    buffer.append(0.02)

    assert buffer.size == 2
    assert buffer.is_empty is False
    assert buffer.total_added == 2
    assert buffer.total_evicted == 0

    np.testing.assert_allclose(
        buffer.snapshot(),
        [0.01, 0.02],
    )


def test_fifo_eviction(buffer):

    for score in [0.01, 0.02, 0.03, 0.04]:
        buffer.append(score)

    assert buffer.size == 3
    assert buffer.is_full is True
    assert buffer.total_added == 4
    assert buffer.total_evicted == 1

    np.testing.assert_allclose(
        buffer.snapshot(),
        [0.02, 0.03, 0.04],
    )


def test_multiple_evictions(buffer):

    for score in range(10):
        buffer.append(float(score))

    assert buffer.total_added == 10
    assert buffer.total_evicted == 7
    assert buffer.size == 3

    np.testing.assert_allclose(
        buffer.snapshot(),
        [7.0, 8.0, 9.0],
    )


def test_fill_ratio(buffer):

    buffer.append(0.01)

    assert buffer.fill_ratio == pytest.approx(
        1 / 3
    )

    buffer.append(0.02)
    buffer.append(0.03)

    assert buffer.fill_ratio == 1.0


def test_readiness(buffer):

    assert buffer.is_ready(2) is False

    buffer.append(0.01)

    assert buffer.is_ready(2) is False

    buffer.append(0.02)

    assert buffer.is_ready(2) is True


@pytest.mark.parametrize(
    "capacity",
    [0, -1, 1.5, True, None, "3"],
)
def test_invalid_capacity(capacity):

    with pytest.raises(ValueError):
        ScoreBuffer(capacity=capacity)


@pytest.mark.parametrize(
    "score",
    [
        -0.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        None,
        "0.01",
    ],
)
def test_invalid_scores(buffer, score):

    with pytest.raises(ValueError):
        buffer.append(score)

    assert buffer.size == 0
    assert buffer.total_added == 0
    assert buffer.total_evicted == 0


@pytest.mark.parametrize(
    "min_samples",
    [0, -1, 4, 1.5, True, None],
)
def test_invalid_min_samples(
    buffer,
    min_samples,
):

    with pytest.raises(ValueError):
        buffer.is_ready(min_samples)


def test_snapshot_is_independent(buffer):

    buffer.append(0.01)
    buffer.append(0.02)

    snapshot = buffer.snapshot()
    snapshot[0] = 999.0

    assert buffer.snapshot()[0] == pytest.approx(
        0.01
    )


def test_snapshot_dtype(buffer):

    buffer.append(0.01)

    assert buffer.snapshot().dtype == np.float64


def test_empty_snapshot(buffer):

    snapshot = buffer.snapshot()

    assert snapshot.size == 0
    assert snapshot.shape == (0,)
    assert snapshot.dtype == np.float64


def test_clear_preserves_counters(buffer):

    for score in [0.01, 0.02, 0.03, 0.04]:
        buffer.append(score)

    buffer.clear()

    assert buffer.is_empty is True
    assert buffer.total_added == 4
    assert buffer.total_evicted == 1


def test_reset_clears_counters(buffer):

    for score in [0.01, 0.02, 0.03, 0.04]:
        buffer.append(score)

    buffer.reset()

    assert buffer.is_empty is True
    assert buffer.total_added == 0
    assert buffer.total_evicted == 0


def test_buffer_statistics(buffer):

    for score in [0.01, 0.02, 0.03]:
        buffer.append(score)

    stats = buffer.statistics()

    assert stats["capacity"] == 3
    assert stats["size"] == 3
    assert stats["fill_ratio"] == 1.0
    assert stats["is_full"] is True
    assert stats["total_added"] == 3
    assert stats["total_evicted"] == 0

    assert stats["min_score"] == pytest.approx(0.01)
    assert stats["max_score"] == pytest.approx(0.03)
    assert stats["mean_score"] == pytest.approx(0.02)
    assert stats["median_score"] == pytest.approx(0.02)

    assert stats["std_score"] == pytest.approx(
        np.std([0.01, 0.02, 0.03])
    )


def test_empty_buffer_statistics(buffer):

    stats = buffer.statistics()

    assert stats["size"] == 0
    assert stats["fill_ratio"] == 0.0
    assert stats["min_score"] is None
    assert stats["max_score"] is None
    assert stats["mean_score"] is None
    assert stats["median_score"] is None
    assert stats["std_score"] is None


def test_zero_score(buffer):

    buffer.append(0.0)

    assert buffer.size == 1
    assert buffer.snapshot()[0] == 0.0


def test_capacity_one():

    buffer = ScoreBuffer(capacity=1)

    buffer.append(0.01)
    buffer.append(0.02)

    assert buffer.size == 1
    assert buffer.total_evicted == 1

    np.testing.assert_allclose(
        buffer.snapshot(),
        [0.02],
    )


def test_invalid_score_does_not_evict(buffer):

    for score in [0.01, 0.02, 0.03]:
        buffer.append(score)

    with pytest.raises(ValueError):
        buffer.append(float("nan"))

    assert buffer.total_added == 3
    assert buffer.total_evicted == 0

    np.testing.assert_allclose(
        buffer.snapshot(),
        [0.01, 0.02, 0.03],
    )
