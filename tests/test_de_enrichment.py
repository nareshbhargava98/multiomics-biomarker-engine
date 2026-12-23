import numpy as np
import pytest
from scipy import stats

from mobiomarker.de import bh_fdr, differential_expression, rank_markers
from mobiomarker.enrichment import hypergeometric_ora


def test_bh_fdr_matches_hand_computed_example():
    p = [0.01, 0.04, 0.03, 0.005, 0.20]
    # sorted: 0.005,0.01,0.03,0.04,0.20 ; p*m/rank = 0.025,0.025,0.05,0.05,0.20 ; already monotone
    expected = [0.025, 0.05, 0.05, 0.025, 0.20]
    assert bh_fdr(p) == pytest.approx(expected)


def test_bh_fdr_enforces_monotonicity_cap_and_nan():
    p = np.array([0.01, 0.02, 0.025, np.nan, 0.9, 0.95])
    # m=5 non-NaN: raw = .05, .05, .04167, 1.125, .95 -> cummin from top: .04167,.04167,.04167,.95,.95
    q = bh_fdr(p)
    assert q[:3] == pytest.approx([0.025 * 5 / 3] * 3)
    assert np.isnan(q[3])
    assert q[4] == pytest.approx(0.95) and q[5] == pytest.approx(0.95)
    assert np.nanmax(q) <= 1.0


def test_bh_fdr_agrees_with_scipy_when_available():
    rng = np.random.default_rng(0)
    p = rng.random(200) ** 2
    if hasattr(stats, "false_discovery_control"):
        assert bh_fdr(p) == pytest.approx(stats.false_discovery_control(p, method="bh"))


def make_expression(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(5, 1, (100, 40))
    g1 = np.zeros(40, bool)
    g1[:20] = True
    x[:10, g1] += 2.0  # 10 truly up-regulated features (log2FC = 2)
    return x, g1


def test_welch_de_detects_planted_features_and_log2fc():
    x, g1 = make_expression()
    t = differential_expression(x, g1, ~g1, [f"F{i}" for i in range(100)])
    sig = np.flatnonzero(t.significant(0.05))
    assert set(range(10)) <= set(sig.tolist())
    assert len(set(sig.tolist()) - set(range(10))) <= 2
    assert np.mean(t.log2fc[:10]) == pytest.approx(2.0, abs=0.3)
    ref = stats.ttest_ind(x[0, g1], x[0, ~g1], equal_var=False)
    assert t.pvalue[0] == pytest.approx(ref.pvalue)


def test_mannwhitney_option_and_constant_features():
    x, g1 = make_expression(1)
    x[50] = 3.0  # constant feature -> untestable
    t = differential_expression(x, g1, ~g1, [f"F{i}" for i in range(100)], method="mannwhitney")
    assert np.isnan(t.pvalue[50]) and np.isnan(t.qvalue[50])
    assert set(range(10)) <= set(np.flatnonzero(t.significant(0.05)).tolist())
    with pytest.raises(ValueError):
        differential_expression(x, g1, ~g1, [], method="ttest")


def test_rank_markers_one_vs_rest():
    rng = np.random.default_rng(2)
    x = rng.normal(5, 0.5, (60, 45))
    labels = np.repeat([0, 1, 2], 15)
    for c in range(3):
        x[c * 5:(c + 1) * 5, labels == c] += 3
    markers = rank_markers(x, labels, [f"F{i}" for i in range(60)], min_lfc=1.0)
    for cm in markers:
        assert sorted(cm.markers) == list(range(cm.cluster * 5, cm.cluster * 5 + 5))
        assert all(cm.table.log2fc[i] > 1 for i in cm.markers)


def test_hypergeometric_ora_hand_computed():
    universe = [f"G{i}" for i in range(100)]
    sets = {"S1": universe[:10], "S2": universe[50:70], "TINY": universe[:2]}
    query = universe[:5] + universe[90:95]  # 5 of S1, 0 of S2
    rows = {r.gene_set: r for r in hypergeometric_ora(query, sets, universe)}
    assert "TINY" not in rows  # below min_set_size
    s1 = rows["S1"]
    assert (s1.overlap, s1.set_size, s1.query_size, s1.universe_size) == (5, 10, 10, 100)
    # P(X>=5) for Hypergeom(M=100, n=10, N=10) by explicit summation of the pmf
    from math import comb
    expected = sum(comb(10, k) * comb(90, 10 - k) for k in range(5, 11)) / comb(100, 10)
    assert s1.pvalue == pytest.approx(expected, rel=1e-9)
    assert s1.fold_enrichment == pytest.approx(5.0)
    assert rows["S2"].pvalue == pytest.approx(1.0)
    assert s1.qvalue == pytest.approx(min(1.0, expected * 2))
