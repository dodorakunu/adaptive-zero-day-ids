import numpy as np
import pytest

from src.adaptation.sample_pool import AdaptationSamplePool
from src.threshold.sample_selector import ConfidenceSampleSelector


def test_sample_pool_filters_anomalies_and_uncertain_vectors():
    selector = ConfidenceSampleSelector(
        confidence_threshold=0.05,
        anomaly_threshold=0.20,
    )
    pool = AdaptationSamplePool(
        selector=selector,
        max_samples=10,
        input_dim=4,
        preprocessing_id="prep-1",
    )

    # 8 high-confidence normal, 1 uncertain normal, 1 anomaly
    for i in range(8):
        res = pool.observe(np.full(4, float(i), dtype=np.float32), 0.02, preprocessing_id="prep-1")
        assert res.accepted

    res_unc = pool.observe(np.full(4, 99.0, dtype=np.float32), 0.12, preprocessing_id="prep-1")
    assert not res_unc.accepted
    assert res_unc.category == "uncertain_normal"

    res_anom = pool.observe(np.full(4, 999.0, dtype=np.float32), 0.50, preprocessing_id="prep-1")
    assert not res_anom.accepted
    assert res_anom.category == "anomaly"

    assert pool.total_seen == 10
    assert pool.accepted_size == 8
    assert pool.uncertain_count == 1
    assert pool.anomaly_count == 1
    assert pool.confidence_ratio == pytest.approx(0.80)
    assert pool.anomaly_ratio == pytest.approx(0.10)
    assert pool.is_window_ready(10)
    assert not pool.is_window_ready(11)

    vectors = pool.snapshot_vectors()
    assert vectors.shape == (8, 4)
    assert 99.0 not in vectors[:, 0]
    assert 999.0 not in vectors[:, 0]


def test_sample_pool_rejects_invalid_inputs_and_clears_cleanly():
    selector = ConfidenceSampleSelector(confidence_threshold=0.1, anomaly_threshold=0.5)
    pool = AdaptationSamplePool(selector=selector, max_samples=5, input_dim=3, preprocessing_id="prep-x")

    with pytest.raises(ValueError, match="Preprocessing version mismatch"):
        pool.observe(np.zeros(3, dtype=np.float32), 0.01, preprocessing_id="prep-y")

    with pytest.raises(ValueError, match="non-finite"):
        pool.observe(np.array([1.0, np.inf, 0.0], dtype=np.float32), 0.01, preprocessing_id="prep-x")

    pool.observe(np.ones(3, dtype=np.float32), 0.01, preprocessing_id="prep-x")
    pool.clear()
    assert pool.total_seen == 0
    assert pool.accepted_size == 0
    assert pool.snapshot_vectors().shape == (0, 3)
