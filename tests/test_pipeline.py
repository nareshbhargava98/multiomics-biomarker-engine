import numpy as np
import pytest

from mobiomarker import synthetic
from mobiomarker.cli import main
from mobiomarker.clustering import adjusted_rand_index
from mobiomarker.io import read_gene_sets, read_matrix
from mobiomarker.pipeline import PipelineConfig, run_pipeline
from mobiomarker.stratify import compare_binary, compare_continuous


@pytest.fixture(scope="module")
def cohort():
    return synthetic.simulate_cohort(n_per_subtype=(40, 35, 30), n_genes=800, seed=11)


@pytest.fixture(scope="module")
def result(cohort):
    clinical = [{k: str(v) for k, v in r.items()} for r in cohort.clinical]
    return run_pipeline(cohort.rna_counts, cohort.gene_sets, clinical, cohort.protein, PipelineConfig(seed=0))


def test_pipeline_recovers_simulated_subtypes(cohort, result):
    assert result.selection.best_k == 3
    assert adjusted_rand_index(result.labels, cohort.true_subtype) > 0.95


def test_markers_and_enrichment_point_to_true_programs(cohort, result):
    for cm in result.markers:
        # map cluster to dominant true subtype
        true = np.bincount(cohort.true_subtype[result.labels == cm.cluster]).argmax()
        program = set(cohort.program_genes[synthetic.SUBTYPE_NAMES[true]])
        top = set(cm.marker_names[:20])
        assert len(top & program) >= 18
        best = result.enrichment[result.subtype_names[cm.cluster]][0]
        assert best.gene_set.startswith(f"SYN_PROGRAM_{synthetic.SUBTYPE_NAMES[true]}")
        assert best.qvalue < 1e-10


def test_outcomes_differ_across_subtypes(result):
    tests = {t.outcome: t for t in result.outcome_tests}
    assert tests["pfs_months"].test == "Kruskal-Wallis" and tests["pfs_months"].pvalue < 1e-3
    assert tests["responder"].pvalue < 0.05


def test_assignment_of_new_subjects_matches_training_clusters(cohort, result):
    labels = result.model.assign(cohort.rna_counts)
    assert labels == result.subtypes or adjusted_rand_index(labels, result.labels) > 0.95


def test_compare_continuous_and_binary_against_scipy():
    rng = np.random.default_rng(0)
    vals = np.r_[rng.normal(0, 1, 30), rng.normal(2, 1, 30)]
    groups = ["a"] * 30 + ["b"] * 30
    t = compare_continuous(vals, groups)
    from scipy import stats
    assert t.pvalue == pytest.approx(stats.kruskal(vals[:30], vals[30:]).pvalue)
    assert len(t.pairwise) == 1
    b = compare_binary(np.array([1] * 3 + [0] * 7 + [1] * 8 + [0] * 2), ["x"] * 10 + ["y"] * 10)
    assert b.test == "Fisher exact"  # 2x2 with small expected counts
    assert b.per_group["x"]["rate"] == pytest.approx(0.3)


def test_bundled_files_load_and_are_labelled_synthetic():
    m = read_matrix(synthetic.DATA_DIR / "synthetic_rna_counts.csv")
    assert m.values.shape == (1500, 150) and np.all(m.values >= 0)
    sets = read_gene_sets(synthetic.DATA_DIR / "synthetic_gene_sets.json")
    assert all(name.startswith("SYN_") for name in sets)


def test_simulation_is_seeded():
    a = synthetic.simulate_cohort(n_per_subtype=(5, 5, 5), n_genes=600, seed=3)
    b = synthetic.simulate_cohort(n_per_subtype=(5, 5, 5), n_genes=600, seed=3)
    assert np.array_equal(a.rna_counts.values, b.rna_counts.values)


def test_cli_demo_runs(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "Selected k = 3" in out and "ARI = 1.000" in out
