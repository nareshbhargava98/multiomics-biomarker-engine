"""Plain-file I/O helpers (stdlib ``csv`` / ``json`` + numpy; no pandas)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


@dataclass
class FeatureMatrix:
    """A features x samples matrix with labels.

    ``values[i, j]`` is feature ``features[i]`` in sample ``samples[j]``.
    """

    values: np.ndarray
    features: list[str]
    samples: list[str]

    def __post_init__(self) -> None:
        if self.values.shape != (len(self.features), len(self.samples)):
            raise ValueError(f"shape {self.values.shape} does not match labels "
                             f"({len(self.features)}, {len(self.samples)})")

    def subset_features(self, mask: np.ndarray) -> "FeatureMatrix":
        idx = np.flatnonzero(mask) if mask.dtype == bool else np.asarray(mask)
        return FeatureMatrix(self.values[idx], [self.features[i] for i in idx], list(self.samples))

    def subset_samples(self, idx: Sequence[int]) -> "FeatureMatrix":
        idx = np.asarray(idx, dtype=int)
        return FeatureMatrix(self.values[:, idx], list(self.features), [self.samples[i] for i in idx])


def read_matrix(path: str | Path) -> FeatureMatrix:
    """Read a CSV whose header is ``feature_id,<sample...>`` and rows are features."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        feats, rows = [], []
        for row in reader:
            feats.append(row[0])
            rows.append([float(x) if x != "" else np.nan for x in row[1:]])
    return FeatureMatrix(np.asarray(rows, dtype=float).reshape(len(feats), len(header) - 1), feats, header[1:])


def write_matrix(path: str | Path, m: FeatureMatrix, integer: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["feature_id", *m.samples])
        for f, row in zip(m.features, m.values):
            w.writerow([f, *(str(int(v)) if integer else f"{v:.4f}" for v in row)])


def read_table(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return [dict(r) for r in csv.DictReader(handle)]


def write_table(path: str | Path, rows: Sequence[Mapping[str, object]], fields: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(fields))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def read_gene_sets(path: str | Path) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return {k: list(v) for k, v in data["gene_sets"].items()}
