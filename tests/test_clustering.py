import numpy as np
import pytest

from mobiomarker.clustering import (adjusted_rand_index, choose_k, kmeans, kmeans_plus_plus, label_propagation,
                                    silhouette_score)
from mobiomarker.reduction import knn_graph


def blobs(seed=0, n=40, centers=((0, 0), (8, 0), (0, 8), (8, 8)), sd=0.6):
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal(c, sd, (n, 2)) for c in centers])
    y = np.repeat(np.arange(len(centers)), n)
    return x, y


def test_kmeans_recovers_well_separated_clusters():
    x, y = blobs()
    res = kmeans(x, 4, n_init=5, seed=1)
    assert adjusted_rand_index(res.labels, y) == pytest.approx(1.0)
    found = sorted(map(tuple, np.round(res.centers)))
    assert found == [(0, 0), (0, 8), (8, 0), (8, 8)]
    assert np.array_equal(res.predict(x), res.labels)


def test_kmeans_restarts_never_worse_and_deterministic():
    x, _ = blobs(seed=2, sd=2.5)
    one = kmeans(x, 4, n_init=1, seed=3)
    many = kmeans(x, 4, n_init=20, seed=3)
    assert many.inertia <= one.inertia + 1e-9
    again = kmeans(x, 4, n_init=20, seed=3)
    assert np.array_equal(many.labels, again.labels)


def test_kmeans_plus_plus_spreads_seeds_across_blobs():
    # k-means++ is randomised; it should place one seed per blob far more often
    # than uniform seeding (4!/4^4 = 9.4% chance of one-per-blob).
    x, y = blobs()
    hits_pp = hits_uniform = 0
    for s in range(100):
        rng = np.random.default_rng(s)
        c = kmeans_plus_plus(x, 4, rng)
        owners = {int(np.argmin(np.linalg.norm(np.array([[0, 0], [8, 0], [0, 8], [8, 8]]) - ci, axis=1))) for ci in c}
        hits_pp += len(owners) == 4
        hits_uniform += len(set(y[rng.choice(len(x), 4, replace=False)].tolist())) == 4
    assert hits_pp >= 85
    assert hits_uniform < 30


def test_silhouette_hand_example():
    # points 0,1 in cluster A and 10,11 in B on a line
    x = np.array([[0.0], [1.0], [10.0], [11.0]])
    lab = np.array([0, 0, 1, 1])
    # point 0: a=1, b=mean(10,11)=10.5 -> 9.5/10.5 ; point 1: a=1, b=9.5 -> 8.5/9.5 (symmetric for B)
    expected = (9.5 / 10.5 + 8.5 / 9.5) / 2
    assert silhouette_score(x, lab) == pytest.approx(expected)


def test_choose_k_by_silhouette_finds_true_k():
    x, _ = blobs()
    sel = choose_k(x, range(2, 7), n_init=5, seed=0)
    assert sel.best_k == 4
    assert sel.scores[4] == max(sel.scores.values())


def test_choose_k_rejects_singleton_outlier_partition():
    x, y = blobs(centers=((0, 0), (8, 0)), n=50)
    x = np.vstack([x, [[4.0, 25.0]]])  # one far outlier
    sel = choose_k(x, range(2, 5), n_init=5, seed=0)
    assert np.bincount(sel.result.labels).min() >= 3
    assert sel.best_k == 2


def test_label_propagation_recovers_graph_communities():
    x, y = blobs(centers=((0, 0), (10, 0), (5, 9)), n=30)
    g = knn_graph(x, k=8)
    for seed in range(3):
        assert adjusted_rand_index(label_propagation(g, seed=seed), y) == pytest.approx(1.0)
    # without the aggregation pass plain label propagation fragments the blobs
    raw = label_propagation(g, seed=0, merge_threshold=0.0)
    assert len(np.unique(raw)) > 3


def test_adjusted_rand_index_properties():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert adjusted_rand_index(a, a) == 1.0
    assert adjusted_rand_index(a, np.array([5, 5, 9, 9, 7, 7])) == 1.0  # label permutation invariant
    # hand computed: contingency [[1,1],[1,1]] style example
    a2 = np.array([0, 0, 1, 1])
    b2 = np.array([0, 1, 0, 1])
    # sum_comb=0, sum_a=2, sum_b=2, total=6 -> expected 2/3, max 2 -> (0-2/3)/(2-2/3) = -0.5
    assert adjusted_rand_index(a2, b2) == pytest.approx(-0.5)
