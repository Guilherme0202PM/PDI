"""Gráficos da Parte 4 (paleta segura para daltonismo; VP = aqua, FP = laranja, FN = azul)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from consolidation import MEAN_COLUMN, SELECTED_COLUMN, STD_COLUMN, VALUE_COLUMN, panels
from evaluation import JACCARD_THRESHOLD, ErrorLabel, error_map
from pipeline import TraceFrame
from statistical_analysis import FriedmanResult

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
BLUE, ORANGE, AQUA = SERIES[0], SERIES[1], SERIES[2]
TEXT_PRIMARY, TEXT_SECONDARY, GRID, NEUTRAL, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#9a9893", "#fcfcfb"
IMPROVED, WORSENED = BLUE, ORANGE
ERROR_COLORS = {ErrorLabel.TP: AQUA, ErrorLabel.FP: ORANGE, ErrorLabel.FN: BLUE}
ERROR_NAMES = {ErrorLabel.TP: "VP (acerto)", ErrorLabel.FP: "FP (sobra)", ErrorLabel.FN: "FN (falta)"}
OVERLAY_ALPHA = 0.55
LINE_WIDTH = 2
THIN_LINE = 0.8
MARKER_SIZE = 8
PANEL_SIZE = 3.2
MAX_SERIES = len(SERIES)
MIN_Y_SPAN = 0.05


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": THIN_LINE,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def hex_to_rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float64)


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def error_overlay(image_bgr: np.ndarray, predicted: np.ndarray, reference: np.ndarray, alpha: float = OVERLAY_ALPHA):
    rgb = to_rgb(image_bgr).astype(np.float64)
    labels = error_map(predicted, reference)
    for label, color in ERROR_COLORS.items():
        region = labels == label
        rgb[region] = (1 - alpha) * rgb[region] + alpha * hex_to_rgb(color)
    return rgb.clip(0, 255).astype(np.uint8)


def error_legend() -> list[Patch]:
    return [Patch(facecolor=ERROR_COLORS[label], label=ERROR_NAMES[label]) for label in ERROR_COLORS]


def grid_axes(count: int, columns: int, size: float = PANEL_SIZE) -> tuple[plt.Figure, np.ndarray]:
    rows = int(np.ceil(count / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(columns * size, rows * size), squeeze=False)
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    return figure, axes.flat


def show_image(ax: plt.Axes, image: np.ndarray, title: str) -> None:
    ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def plot_error_gallery(cases: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]], columns: int = 4) -> plt.Figure:
    figure, axes = grid_axes(len(cases), columns)
    for ax, (title, image, predicted, reference) in zip(axes, cases):
        show_image(ax, error_overlay(image, predicted, reference), title)
    figure.legend(handles=error_legend(), loc="lower center", ncol=len(ERROR_COLORS))
    figure.subplots_adjust(bottom=0.08)
    return figure


def step_visual(frame: TraceFrame) -> np.ndarray:
    sample = frame.sample
    if sample.mask is not None:
        return error_overlay(sample.image, sample.mask, sample.reference)
    if sample.channel is not None:
        visible = sample.channel.copy()
        if sample.valid is not None and not sample.valid.all():
            visible[~sample.valid] = 0
        return visible
    return to_rgb(sample.image)


def step_title(frame: TraceFrame) -> str:
    if frame.evaluation is None:
        return frame.name
    return f"{frame.name}\nDice {frame.evaluation.metrics.dice:.3f}"


def plot_step_trace(frames: Sequence[TraceFrame], columns: int = 4) -> plt.Figure:
    figure, axes = grid_axes(len(frames), columns)
    for ax, frame in zip(axes, frames):
        show_image(ax, step_visual(frame), step_title(frame))
    figure.legend(handles=error_legend(), loc="lower center", ncol=len(ERROR_COLORS))
    return figure


def ecdf(values: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    data = np.sort(np.asarray(values, dtype=float))
    return data, np.arange(1, data.size + 1) / data.size


def plot_ecdf(table: pd.DataFrame, metric: str, by: str, threshold: float | None = None, title: str = "") -> plt.Figure:
    figure, ax = plt.subplots(figsize=(7, 4.5))
    groups = list(table.groupby(by, sort=False))[:MAX_SERIES]
    for color, (name, group) in zip(SERIES, groups):
        x, y = ecdf(group[metric])
        ax.step(x, y, where="post", color=color, linewidth=LINE_WIDTH, label=str(name))
    if threshold is not None:
        ax.axvline(threshold, color=NEUTRAL, linestyle="--", linewidth=THIN_LINE)
        ax.annotate(
            f"limiar {threshold:g}",
            (threshold, 0.02),
            color=TEXT_SECONDARY,
            fontsize=8,
            xytext=(4, 0),
            textcoords="offset points",
        )
    ax.set_xlabel(metric)
    ax.set_ylabel("proporção de imagens com valor <= x")
    ax.set_ylim(0, 1.01)
    ax.set_title(title)
    ax.legend(loc="upper left")
    return figure


def plot_paired_slopes(
    before: pd.Series, after: pd.Series, labels: tuple[str, str], metric: str = "dice", title: str = ""
) -> plt.Figure:
    paired = pd.concat([before.rename("before"), after.rename("after")], axis=1).dropna()
    delta = paired["after"] - paired["before"]
    figure, ax = plt.subplots(figsize=(5, 6))
    for (_, row), change in zip(paired.iterrows(), delta):
        color = IMPROVED if change > 0 else WORSENED if change < 0 else NEUTRAL
        ax.plot([0, 1], [row["before"], row["after"]], color=color, alpha=0.45, linewidth=THIN_LINE)
    ax.plot(
        [0, 1],
        [paired["before"].mean(), paired["after"].mean()],
        color=TEXT_PRIMARY,
        linewidth=3,
        marker="o",
        markersize=MARKER_SIZE,
        label="média",
    )
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylabel(metric)
    counts = f"melhorou {int((delta > 0).sum())} | piorou {int((delta < 0).sum())} | igual {int((delta == 0).sum())}"
    ax.set_title(f"{title}\n{counts}" if title else counts)
    handles = [Patch(color=IMPROVED, label="melhorou"), Patch(color=WORSENED, label="piorou")]
    ax.legend(handles=[*handles, *ax.get_legend_handles_labels()[0]], loc="lower right")
    return figure


def plot_waterfall(path: pd.DataFrame, title: str = "", label_column: str = "etapa") -> plt.Figure:
    figure, ax = plt.subplots(figsize=(9, 4.5))
    start = path["media"].iloc[0]
    ax.bar(0, start, color=NEUTRAL, width=0.6)
    ax.annotate(f"{start:.3f}", (0, start), ha="center", va="bottom", fontsize=8, color=TEXT_PRIMARY)
    level = start
    for position, delta in enumerate(path["delta"].iloc[1:], start=1):
        color = IMPROVED if delta >= 0 else WORSENED
        ax.bar(position, delta, bottom=level, color=color, width=0.6)
        ax.annotate(
            f"{delta:+.3f}",
            (position, max(level, level + delta)),
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT_PRIMARY,
        )
        level += delta
    final = len(path)
    ax.bar(final, level, color=TEXT_SECONDARY, width=0.6)
    ax.annotate(f"{level:.3f}", (final, level), ha="center", va="bottom", fontsize=8, color=TEXT_PRIMARY)
    names = [*path[label_column].tolist(), "final"]
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    low = min(path["media"].min(), level)
    ax.set_ylim(max(0, low - 0.05), min(1, max(path["media"].max(), level) + 0.03))
    ax.set_ylabel("Dice médio")
    ax.set_title(title)
    return figure


def plot_contributions(table: pd.DataFrame, title: str = "", label_column: str = "etapa") -> plt.Figure:
    ordered = table.sort_values("delta_medio")
    figure, ax = plt.subplots(figsize=(7, 0.45 * len(ordered) + 1.5))
    colors = [IMPROVED if value >= 0 else WORSENED for value in ordered["delta_medio"]]
    errors = np.vstack([ordered["delta_medio"] - ordered["ic_inf"], ordered["ic_sup"] - ordered["delta_medio"]])
    ax.barh(ordered[label_column], ordered["delta_medio"], color=colors, height=0.6)
    ax.errorbar(
        ordered["delta_medio"],
        ordered[label_column],
        xerr=errors,
        fmt="none",
        ecolor=TEXT_PRIMARY,
        elinewidth=THIN_LINE,
        capsize=3,
    )
    for y, (_, row) in enumerate(ordered.iterrows()):
        marker = "*" if row.get("p_holm", 1) < 0.05 else ""
        ax.annotate(
            f"{row['delta_medio']:+.4f}{marker}",
            (row["ic_sup"], y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=THIN_LINE)
    ax.set_xlabel("variação no Dice (IC 95% bootstrap; * p < 0,05 Holm)")
    ax.set_title(title)
    return figure


def plot_critical_difference(result: FriedmanResult, groups: Sequence[Sequence[str]], title: str = "") -> plt.Figure:
    ranks = result.average_ranks
    k = len(ranks)
    figure, ax = plt.subplots(figsize=(10, 0.32 * k + 2.2))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-((k + 1) // 2 + 1), 2.2)
    ax.axis("off")
    ax.hlines(0, 1, k, color=TEXT_PRIMARY, linewidth=1)
    for tick in range(1, k + 1):
        ax.vlines(tick, 0, 0.25, color=TEXT_PRIMARY, linewidth=1)
        ax.text(tick, 0.45, str(tick), ha="center", fontsize=8, color=TEXT_SECONDARY)
    cd_start = 1
    ax.hlines(1.4, cd_start, cd_start + result.critical_difference, color=ORANGE, linewidth=LINE_WIDTH)
    ax.text(cd_start, 1.65, f"CD = {result.critical_difference:.2f}", fontsize=8, color=TEXT_PRIMARY)
    half = (k + 1) // 2
    for index, (name, rank) in enumerate(ranks.items()):
        left = index < half
        depth = -(index + 1) if left else -(k - index)
        x_text = 0.6 if left else k + 0.4
        ax.plot([rank, rank, x_text], [0, depth, depth], color=TEXT_SECONDARY, linewidth=THIN_LINE)
        ax.text(
            x_text,
            depth,
            f"{name} ({rank:.2f})",
            ha="left" if left else "right",
            va="center",
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    for level, group in enumerate(groups, start=1):
        ax.hlines(-0.3 * level, ranks[group[0]], ranks[group[-1]], color=BLUE, linewidth=3)
    p_text = f"Friedman chi2 = {result.statistic:.1f}, p = {result.p_value:.2g}, N = {result.n_images}"
    ax.set_title(f"{title}\n{p_text}" if title else p_text)
    return figure


def plot_boxplot(table: pd.DataFrame, metric: str, by: str, title: str = "", order: Sequence[str] | None = None):
    names = list(order) if order is not None else list(table[by].drop_duplicates())
    data = [table.loc[table[by] == name, metric].dropna() for name in names]
    figure, ax = plt.subplots(figsize=(max(6, 0.9 * len(names) + 2), 4.5))
    ax.boxplot(
        data,
        tick_labels=names,
        showmeans=True,
        medianprops={"color": BLUE, "linewidth": LINE_WIDTH},
        meanprops={"marker": "D", "markerfacecolor": ORANGE, "markeredgecolor": SURFACE},
        flierprops={"markersize": 3, "markeredgecolor": NEUTRAL},
    )
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel(metric)
    ax.set_title(title)
    return figure


def expand_to_minimum_span(ax: plt.Axes, values: np.ndarray, span: float = MIN_Y_SPAN) -> None:
    low, high = ax.get_ylim()
    if high - low >= span:
        return
    center = (np.nanmin(values) + np.nanmax(values)) / 2
    ax.set_ylim(center - span / 2, center + span / 2)


def plot_sensitivity_panels(table: pd.DataFrame, columns: int = 4) -> plt.Figure:
    groups = panels(table)
    figure, axes = grid_axes(len(groups), columns, size=3.4)
    for ax, ((stage, parameter, metric), group) in zip(axes, groups):
        x = np.arange(len(group))
        errors = group[STD_COLUMN].fillna(0).to_numpy()
        ax.errorbar(
            x,
            group[MEAN_COLUMN],
            yerr=errors,
            color=BLUE,
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=5,
            capsize=2,
            elinewidth=THIN_LINE,
        )
        selected = group[SELECTED_COLUMN].to_numpy()
        ax.scatter(
            x[selected],
            group[MEAN_COLUMN][selected],
            s=90,
            facecolor="none",
            edgecolor=ORANGE,
            linewidth=LINE_WIDTH,
            zorder=3,
        )
        ax.set_xticks(x, group[VALUE_COLUMN], rotation=45, fontsize=7)
        expand_to_minimum_span(ax, group[MEAN_COLUMN].to_numpy())
        ax.set_title(f"{stage}\n{parameter}", fontsize=8)
        ax.set_ylabel(metric, fontsize=8)
    figure.legend(handles=[Patch(facecolor="none", edgecolor=ORANGE, label="valor escolhido")], loc="lower center")
    return figure


def plot_feature_bins(binned: pd.DataFrame, columns: int = 3) -> plt.Figure:
    groups = list(binned.groupby("variavel", sort=False))
    figure, axes = grid_axes(len(groups), columns, size=3.6)
    for ax, (feature, group) in zip(axes, groups):
        x = np.arange(len(group))
        ax.bar(x, group["media"], color=BLUE, width=0.6)
        ax.errorbar(
            x,
            group["media"],
            yerr=group["desvio"].fillna(0),
            fmt="none",
            ecolor=TEXT_PRIMARY,
            elinewidth=THIN_LINE,
            capsize=3,
        )
        ax.set_xticks(x, group["faixa"], rotation=30, fontsize=7, ha="right")
        ax.set_title(feature, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Dice médio")
    return figure


def plot_categories(summary: pd.DataFrame, title: str = "") -> plt.Figure:
    ordered = summary.sort_values("n")
    figure, ax = plt.subplots(figsize=(7, 0.5 * len(ordered) + 1.5))
    colors = [AQUA if name == "sucesso" else ORANGE for name in ordered["categoria"]]
    ax.barh(ordered["categoria"], ordered["n"], color=colors, height=0.6)
    for y, (_, row) in enumerate(ordered.iterrows()):
        ax.annotate(
            f"{int(row['n'])} ({row['proporcao']:.0%})",
            (row["n"], y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    ax.set_xlabel("imagens")
    ax.set_title(title or f"Categorias de falha (sucesso = Jaccard >= {JACCARD_THRESHOLD:g})")
    return figure


apply_style()
