"""Parte 4: resumo com IC bootstrap, macro x micro, Wilcoxon pareado, correção de Holm, Friedman + Nemenyi e Spearman."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from evaluation import COUNT_COLUMNS, JACCARD_THRESHOLD, ConfusionCounts, SegmentationMetrics

SEED = 42
BOOTSTRAP_SAMPLES = 10_000
CONFIDENCE = 0.95
ALPHA = 0.05
ID_COLUMN = "id"
COUNT_NAMES = tuple(COUNT_COLUMNS.values())

SUMMARY_STATISTICS = {
    "n": "n",
    "mean": "media",
    "std": "desvio",
    "median": "mediana",
    "q1": "q1",
    "q3": "q3",
    "min": "minimo",
    "max": "maximo",
    "ci_low": "ic_inf",
    "ci_high": "ic_sup",
}


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[..., np.ndarray] = np.mean,
    samples: int = BOOTSTRAP_SAMPLES,
    confidence: float = CONFIDENCE,
    seed: int = SEED,
) -> tuple[float, float]:
    data = np.asarray(values, dtype=float)
    data = data[~np.isnan(data)]
    if data.size == 0:
        return float("nan"), float("nan")
    indices = np.random.default_rng(seed).integers(0, data.size, (samples, data.size))
    estimates = statistic(data[indices], axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(estimates, [tail, 100 - tail])
    return float(low), float(high)


def summarize(values: Sequence[float], seed: int = SEED) -> dict[str, float]:
    data = pd.Series(values, dtype=float).dropna()
    low, high = bootstrap_ci(data.to_numpy(), seed=seed)
    summary = {
        "n": len(data),
        "mean": data.mean(),
        "std": data.std(),
        "median": data.median(),
        "q1": data.quantile(0.25),
        "q3": data.quantile(0.75),
        "min": data.min(),
        "max": data.max(),
        "ci_low": low,
        "ci_high": high,
    }
    return {SUMMARY_STATISTICS[name]: value for name, value in summary.items()}


def describe(table: pd.DataFrame, metrics: Sequence[str], by: Sequence[str] = ()) -> pd.DataFrame:
    groups = table.groupby(list(by), sort=False) if by else [((), table)]
    rows = [
        {**dict(zip(by, key if isinstance(key, tuple) else (key,))), "metrica": metric, **summarize(group[metric])}
        for key, group in groups
        for metric in metrics
    ]
    return pd.DataFrame(rows)


def pass_rate(jaccard: Sequence[float], threshold: float = JACCARD_THRESHOLD) -> float:
    return float(np.mean(np.asarray(jaccard) >= threshold))


def total_counts(table: pd.DataFrame, normalized: bool = False) -> ConfusionCounts:
    counts = table[list(COUNT_NAMES)].astype(float)
    if normalized:
        counts = counts.div(counts.sum(axis=1), axis=0)
    sums = counts.sum()
    return ConfusionCounts(*(sums[column] for column in COUNT_NAMES))


def micro_average(table: pd.DataFrame, normalized: bool = False) -> dict[str, float]:
    counts = total_counts(table, normalized)
    return {**SegmentationMetrics.from_counts(counts).as_dict(), **counts.rates()}


def averaging_comparison(table: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    macro = {metric: table[metric].mean() for metric in metrics}
    micro = micro_average(table)
    weighted = micro_average(table, normalized=True)
    rows = [
        {"media": "macro (por imagem)", **macro},
        {"media": "micro (pixels somados)", **{m: micro[m] for m in metrics if m in micro}},
        {"media": "micro (cada imagem com peso 1)", **{m: weighted[m] for m in metrics if m in weighted}},
    ]
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class PairedTest:
    n: int
    mean_difference: float
    median_difference: float
    ci_low: float
    ci_high: float
    statistic: float
    p_value: float
    rank_biserial: float
    improved: int
    worsened: int

    def as_dict(self) -> dict[str, float]:
        return {
            "n": self.n,
            "delta_medio": self.mean_difference,
            "delta_mediano": self.median_difference,
            "ic_inf": self.ci_low,
            "ic_sup": self.ci_high,
            "wilcoxon_w": self.statistic,
            "p_valor": self.p_value,
            "r_bisserial": self.rank_biserial,
            "melhorou": self.improved,
            "piorou": self.worsened,
        }


def rank_biserial(differences: np.ndarray) -> float:
    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    positive, negative = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
    return float((positive - negative) / (positive + negative))


def paired_test(after: Sequence[float], before: Sequence[float], seed: int = SEED) -> PairedTest:
    differences = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    low, high = bootstrap_ci(differences, seed=seed)
    if np.any(differences != 0):
        statistic, p_value = stats.wilcoxon(differences, zero_method="wilcox")
    else:
        statistic, p_value = 0.0, 1.0
    return PairedTest(
        n=differences.size,
        mean_difference=float(differences.mean()),
        median_difference=float(np.median(differences)),
        ci_low=low,
        ci_high=high,
        statistic=float(statistic),
        p_value=float(p_value),
        rank_biserial=rank_biserial(differences),
        improved=int(np.sum(differences > 0)),
        worsened=int(np.sum(differences < 0)),
    )


def holm_correction(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = (len(p) - np.arange(len(p))) * p[order]
    adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


@dataclass(frozen=True)
class FriedmanResult:
    statistic: float
    p_value: float
    average_ranks: pd.Series
    critical_difference: float
    n_images: int
    n_configurations: int


def nemenyi_critical_difference(k: int, n: int, alpha: float = ALPHA) -> float:
    q_alpha = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q_alpha * np.sqrt(k * (k + 1) / (6 * n)))


def friedman_nemenyi(
    table: pd.DataFrame, config_column: str, metric: str, id_column: str = ID_COLUMN, alpha: float = ALPHA
) -> FriedmanResult:
    scores = table.pivot_table(index=id_column, columns=config_column, values=metric, sort=False).dropna()
    statistic, p_value = stats.friedmanchisquare(*(scores[column] for column in scores.columns))
    ranks = scores.rank(axis=1, ascending=False).mean().sort_values()
    n, k = scores.shape
    return FriedmanResult(float(statistic), float(p_value), ranks, nemenyi_critical_difference(k, n, alpha), n, k)


def equivalent_groups(average_ranks: pd.Series, critical_difference: float) -> list[tuple[str, ...]]:
    names, values = list(average_ranks.index), average_ranks.to_numpy()
    groups = []
    for start in range(len(values)):
        end = int(np.searchsorted(values, values[start] + critical_difference, side="right"))
        group = tuple(names[start:end])
        if len(group) > 1 and not any(set(group) <= set(existing) for existing in groups):
            groups.append(group)
    return groups


def spearman_table(table: pd.DataFrame, features: Sequence[str], metric: str) -> pd.DataFrame:
    rows = []
    for feature in features:
        valid = table[[feature, metric]].dropna()
        rho, p_value = stats.spearmanr(valid[feature], valid[metric])
        rows.append({"variavel": feature, "rho_spearman": float(rho), "p_valor": float(p_value), "n": len(valid)})
    result = pd.DataFrame(rows)
    result["p_holm"] = holm_correction(result["p_valor"])
    return result.sort_values("rho_spearman", key=np.abs, ascending=False, ignore_index=True)
