import numpy as np
import pytest

from mobiomarker import preprocess
from mobiomarker.reduction import knn_graph, mfa_integrate, pca, spectral_embedding


def test_cpm_and_log_transform_hand_values():
    counts = np.array([[10, 0], [30, 5], [60, 15]], dtype=float)
    c = preprocess.cpm(counts)
    assert c[:, 0] == pytest.approx([1e5, 3e5, 6e5])
    assert c[:, 1] == pytest.approx([0, 2.5e5, 7.5e5])
    assert c.sum(axis=0) == pytest.approx([1e6, 1e6])
    assert preprocess.log_cpm(counts)[0, 1] == 0.0  # log2(0 + 1)
    with pytest.raises(ValueError):
        preprocess.cpm(np.array([[0.0, 1.0]]))


def test_low_expression_filter():
    counts = np.array([
        [1000, 1000, 1000, 1000],  # always expressed
        [0, 0, 0, 1000],  # expressed in 25% of samples
        [0, 0, 0, 0],
    ], dtype=float) + np.array([[0], [0], [0]])
    counts = np.vstack([counts, np.full((1, 4), 1e6)])  # bulk to set library size
    keep = preprocess.filter_low_expression(counts, min_cpm=10, min_fraction=0.5)
    assert keep.tolist() == [True, False, False, True]
    keep = preprocess.filter_low_expression(counts, min_cpm=10, min_fraction=0.25)
    assert keep.tolist() == [True, True, False, True]


def test_hvf_selects_overdispersed_features():
    rng = np.random.default_rng(1)
    n = 200
    means = np.exp(rng.uniform(1, 6, 400))
    x = rng.poisson(np.repeat(means[:, None], n, 1)).astype(float)
    hv = np.arange(0, 400, 20)  # 20 genes get extra biological variability
    x[hv] = rng.poisson(means[hv, None] * rng.lognormal(0, 1.0, (len(hv), n)))
    top, _ = preprocess.highly_variable_features(np.log2(x + 1), n_top=20, n_bins=10)
    assert len(set(top) & set(hv)) >= 18


def test_pca_reconstructs_known_low_rank_matrix():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(100, 3)) * np.array([10.0, 5.0, 2.0])
    loadings = np.linalg.qr(rng.normal(size=(40, 3)))[0].T
    x = scores @ loadings + 7.0
    res = pca(x, 3)
    assert res.explained_variance_ratio.sum() == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(res.inverse_transform(res.scores), x, atol=1e-9)
    assert np.allclose(res.components @ res.components.T, np.eye(3), atol=1e-10)
    assert res.explained_variance_ratio[0] > res.explained_variance_ratio[1] > res.explained_variance_ratio[2]
    # explained variance equals sample variance of the scores
    assert res.explained_variance == pytest.approx(res.scores.var(axis=0, ddof=1))


def test_pca_matches_covariance_eigendecomposition():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 5)) @ rng.normal(size=(5, 5))
    res = pca(x)
    evals = np.sort(np.linalg.eigvalsh(np.cov(x, rowvar=False)))[::-1]
    assert res.explained_variance == pytest.approx(evals)


def test_mfa_balances_blocks_of_different_size():
    rng = np.random.default_rng(4)
    big = rng.normal(size=(50, 300)) * 5
    small = rng.normal(size=(50, 10))
    _, w = mfa_integrate([big, small], 5)
    s_big = np.linalg.svd(big - big.mean(0), compute_uv=False)[0]
    s_small = np.linalg.svd(small - small.mean(0), compute_uv=False)[0]
    assert w == pytest.approx([1 / s_big, 1 / s_small])


def test_knn_graph_and_spectral_embedding_separate_two_groups():
    rng = np.random.default_rng(5)
    x = np.vstack([rng.normal(0, 1, (30, 4)), rng.normal(10, 1, (30, 4))])
    w = knn_graph(x, k=5)
    assert np.allclose(w, w.T)
    assert w[:30, 30:].sum() == 0  # no edges across well separated groups
    # add one weak bridge so the graph is connected, then first coordinate splits groups
    w[0, 30] = w[30, 0] = 1e-3
    emb = spectral_embedding(w, 2)
    sa, sb = np.sign(emb[:30, 0]), np.sign(emb[30:, 0])
    assert len(set(sa)) == 1 and len(set(sb)) == 1 and sa[0] != sb[0]
