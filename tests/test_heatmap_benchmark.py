import numpy as np
import pytest

from experiments import heatmap_benchmark as benchmark
from experiments.heatmap_metrics import upsample


def pair(result, a, b):
    return next(p for p in result["pairs"] if (p["a"], p["b"]) == (a, b))


def test_paired_differences_see_through_shared_noise():
    rng = np.random.default_rng(0)
    values = np.repeat(rng.random((300, 1)), len(benchmark.METHODS), axis=1)
    values[:, 0] += 0.02 + rng.normal(0, 0.01, 300)
    result = benchmark.compare_means(values)
    raw, rollout = (result["scores"][name]["ci"] for name in ("raw_attention", "rollout"))
    assert raw[0] < rollout[1]  # the separate intervals overlap
    better = pair(result, "raw_attention", "rollout")
    assert better["ci"][0] > 0.015
    assert better["p"] < 0.001
    same = pair(result, "rollout", "legrad")
    assert same["ci"] == [0, 0]
    assert same["p"] == 1


def test_bootstrap_interval_matches_the_normal_one():
    values = np.random.default_rng(1).normal(0.5, 0.1, (400, len(benchmark.METHODS)))
    low, high = benchmark.compare_means(values)["scores"]["legrad"]["ci"]
    assert high - low == pytest.approx(2 * 1.96 * 0.1 / np.sqrt(400), rel=0.1)


def test_holm_by_hand():
    results = {"x": {"pairs": [{"p": 0.03}, {"p": 0.01}]}, "y": {"pairs": [{"p": 0.04}]}}
    benchmark.add_holm(results)
    assert [p["p_holm"] for p in results["x"]["pairs"]] == [0.06, 0.03]
    assert results["y"]["pairs"][0]["p_holm"] == 0.06


def test_centre_prior_is_centred_and_symmetric():
    prior = upsample(benchmark.centre_prior(), benchmark.SIZE)
    assert np.allclose(prior, prior[::-1]) and np.allclose(prior, prior.T)
    assert prior[112, 112] == pytest.approx(prior.max())


def test_cache_is_written_once(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"x": np.arange(3)}

    path = tmp_path / "new" / "x.npz"
    for _ in range(2):
        assert benchmark.cached(path, compute)["x"].tolist() == [0, 1, 2]
    assert len(calls) == 1


def test_failed_computation_leaves_no_cache(tmp_path):
    def fail():
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        benchmark.cached(tmp_path / "x.npz", fail)
    assert not (tmp_path / "x.npz").exists()
