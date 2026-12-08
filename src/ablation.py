"""Parte 4: plano de fatores liga/desliga, exploração em árvore de todas as combinações e análises de contribuição."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import pandas as pd

from dataset import Column as PairColumn
from dataset import Progress
from evaluation import MaskEvaluation
from pipeline import SkipWhenEmpty, parallel_map, read_pair
from postprocessing import SELECTED_CONFIG, Closing, FillHoles, Opening, SelectedConfig, SelectRegion
from preprocessing import SELECTED_PREPROCESSING, PreprocessingConfig, RemoveHair, Sample, SkipHairRemoval, Standardize
from segmentation import (
    SELECTED_REGION_GROWING,
    SELECTED_SEGMENTATION,
    ExcludeVignette,
    ExtractChannel,
    SegmentationConfig,
    SmoothChannel,
)
from state_machine import State
from statistical_analysis import holm_correction, paired_test

METHOD_COLUMN = "metodo"
CONFIG_COLUMN = "configuracao"
FACTOR_COLUMN = "etapa"
ALL_OFF_LABEL = "nenhuma etapa"
ALL_ON_LABEL = "pipeline completo"
LABEL_SEPARATOR = "+"


@dataclass(frozen=True)
class Factor:
    column: str
    label: str
    code: str
    state: State[Sample]
    alternative: State[Sample] | None = None

    def apply(self, sample: Sample, enabled: bool) -> Sample:
        if enabled:
            return self.state.execute(sample)
        return sample if self.alternative is None else self.alternative.execute(sample)


@dataclass(frozen=True)
class Fixed:
    state: State[Sample]


Node = Factor | Fixed

REFINEMENT_FACTORS = {
    Opening: ("abertura", "Abertura", "A"),
    Closing: ("fechamento", "Fechamento", "F"),
    FillHoles: ("buracos", "Preencher buracos", "B"),
    SelectRegion: ("regiao", "Selecionar região", "R"),
}


def refinement_factor(stage: State[Sample]) -> Factor:
    column, label, code = REFINEMENT_FACTORS[type(stage)]
    return Factor(column, label, code, SkipWhenEmpty(stage))


def ablation_plan(
    segmentation: SegmentationConfig,
    preprocessing: PreprocessingConfig = SELECTED_PREPROCESSING,
    postprocessing: SelectedConfig = SELECTED_CONFIG,
) -> list[Node]:
    channel_smoothing = (
        [Factor("suavizacao_canal", "Suavizar canal", "S", SmoothChannel(segmentation.smoothing))]
        if segmentation.smoothing is not None
        else []
    )
    return [
        Fixed(Standardize(preprocessing.size)),
        Factor("pelos", "Remover pelos", "P", RemoveHair(preprocessing), SkipHairRemoval()),
        Fixed(ExtractChannel(segmentation.channel)),
        *channel_smoothing,
        Factor("vinheta", "Excluir vinheta", "V", ExcludeVignette()),
        Fixed(segmentation.states()[-1]),
        *(refinement_factor(stage) for stage in postprocessing.refinement_stages),
        Factor("contorno", "Suavizar contorno", "C", SkipWhenEmpty(postprocessing.smoother)),
    ]


def factors_of(plan: Sequence[Node]) -> list[Factor]:
    return [node for node in plan if isinstance(node, Factor)]


METHOD_PLANS = {
    "otsu": ablation_plan(SELECTED_SEGMENTATION),
    "crescimento": ablation_plan(SELECTED_REGION_GROWING),
}


def configuration_label(levels: dict[str, bool], factors: Sequence[Factor]) -> str:
    enabled = [factor.code for factor in factors if levels[factor.column]]
    if not enabled:
        return ALL_OFF_LABEL
    if len(enabled) == len(factors):
        return ALL_ON_LABEL
    return LABEL_SEPARATOR.join(enabled)


def explore(plan: Sequence[Node], sample: Sample, levels: dict[str, bool] | None = None) -> list[tuple[dict, Sample]]:
    levels = levels or {}
    if not plan:
        return [(levels, sample)]
    node, rest = plan[0], plan[1:]
    if isinstance(node, Fixed):
        return explore(rest, node.state.execute(sample), levels)
    return [
        leaf
        for enabled in (False, True)
        for leaf in explore(rest, node.apply(sample, enabled), {**levels, node.column: enabled})
    ]


def ablate_pair(row: dict, plans: dict[str, list[Node]] = METHOD_PLANS, with_distance: bool = True) -> list[dict]:
    image, reference = read_pair(row)
    start = Sample(image=image, reference=reference)
    rows = []
    for method, plan in plans.items():
        factors = factors_of(plan)
        for levels, result in explore(plan, start):
            evaluation = MaskEvaluation.from_masks(result.mask, result.reference, with_distance)
            rows.append(
                {
                    PairColumn.ID: row[PairColumn.ID],
                    METHOD_COLUMN: method,
                    CONFIG_COLUMN: configuration_label(levels, factors),
                    **levels,
                    **evaluation.as_dict(),
                }
            )
    return rows


def run_ablation(
    pairs: pd.DataFrame,
    plans: dict[str, list[Node]] = METHOD_PLANS,
    workers: int = 1,
    progress: Progress | None = None,
    with_distance: bool = True,
) -> pd.DataFrame:
    task = partial(ablate_pair, plans=plans, with_distance=with_distance)
    batches = parallel_map(task, pairs.to_dict("records"), workers, progress)
    return pd.DataFrame([row for batch in batches for row in batch])


def factor_columns(plans: dict[str, list[Node]] = METHOD_PLANS) -> dict[str, list[Factor]]:
    return {method: factors_of(plan) for method, plan in plans.items()}


def select(table: pd.DataFrame, levels: dict[str, bool]) -> pd.DataFrame:
    mask = pd.Series(True, index=table.index)
    for column, value in levels.items():
        mask &= table[column] == value
    return table[mask]


def per_image(table: pd.DataFrame, levels: dict[str, bool], metric: str) -> pd.Series:
    return select(table, levels).set_index(PairColumn.ID)[metric].sort_index()


def all_levels(factors: Sequence[Factor], enabled: bool) -> dict[str, bool]:
    return {factor.column: enabled for factor in factors}


def contribution_row(kind: str, factor: Factor, with_factor: pd.Series, without_factor: pd.Series) -> dict:
    return {"analise": kind, FACTOR_COLUMN: factor.label, **paired_test(with_factor, without_factor).as_dict()}


def leave_one_out(table: pd.DataFrame, factors: Sequence[Factor], metric: str = "dice") -> pd.DataFrame:
    full = all_levels(factors, True)
    reference = per_image(table, full, metric)
    rows = [
        contribution_row("remover do completo", f, reference, per_image(table, {**full, f.column: False}, metric))
        for f in factors
    ]
    return pd.DataFrame(rows)


def add_one_in(table: pd.DataFrame, factors: Sequence[Factor], metric: str = "dice") -> pd.DataFrame:
    empty = all_levels(factors, False)
    baseline = per_image(table, empty, metric)
    rows = [
        contribution_row("adicionar ao vazio", f, per_image(table, {**empty, f.column: True}, metric), baseline)
        for f in factors
    ]
    return pd.DataFrame(rows)


def main_effect_per_image(table: pd.DataFrame, factor: Factor, metric: str = "dice") -> tuple[pd.Series, pd.Series]:
    grouped = table.groupby([PairColumn.ID, factor.column])[metric].mean().unstack(factor.column)
    return grouped[True].sort_index(), grouped[False].sort_index()


def main_effects(table: pd.DataFrame, factors: Sequence[Factor], metric: str = "dice") -> pd.DataFrame:
    rows = [contribution_row("efeito principal", f, *main_effect_per_image(table, f, metric)) for f in factors]
    return pd.DataFrame(rows)


def contributions(table: pd.DataFrame, factors: Sequence[Factor], metric: str = "dice") -> pd.DataFrame:
    result = pd.concat(
        [
            leave_one_out(table, factors, metric),
            add_one_in(table, factors, metric),
            main_effects(table, factors, metric),
        ],
        ignore_index=True,
    )
    result["p_holm"] = result.groupby("analise")["p_valor"].transform(holm_correction)
    return result


def cumulative_levels(factors: Sequence[Factor]) -> list[tuple[str, dict[str, bool]]]:
    return [
        (
            ALL_OFF_LABEL if count == 0 else factors[count - 1].label,
            {f.column: i < count for i, f in enumerate(factors)},
        )
        for count in range(len(factors) + 1)
    ]


def cumulative_path(table: pd.DataFrame, factors: Sequence[Factor], metric: str = "dice") -> pd.DataFrame:
    rows = []
    previous = None
    for label, levels in cumulative_levels(factors):
        scores = per_image(table, levels, metric)
        rows.append(
            {
                FACTOR_COLUMN: label,
                "media": scores.mean(),
                "delta": 0.0 if previous is None else scores.mean() - previous.mean(),
            }
        )
        previous = scores
    return pd.DataFrame(rows)


def configuration_ranking(table: pd.DataFrame, metric: str = "dice") -> pd.DataFrame:
    grouped = table.groupby([METHOD_COLUMN, CONFIG_COLUMN])[metric]
    ranking = grouped.agg(media="mean", desvio="std", mediana="median").reset_index()
    return ranking.sort_values("media", ascending=False, ignore_index=True)


def comparison_set(table: pd.DataFrame, method: str, factors: Sequence[Factor]) -> pd.DataFrame:
    full = all_levels(factors, True)
    labels = [ALL_ON_LABEL, ALL_OFF_LABEL]
    labels += [configuration_label({**full, f.column: False}, factors) for f in factors]
    subset = table[(table[METHOD_COLUMN] == method) & table[CONFIG_COLUMN].isin(labels)].copy()
    rename = {configuration_label({**full, f.column: False}, factors): f"sem {f.label.lower()}" for f in factors}
    subset[CONFIG_COLUMN] = subset[CONFIG_COLUMN].replace(rename)
    return subset


def cumulative_per_image(table: pd.DataFrame, factors: Sequence[Factor], metric: str = "dice") -> pd.DataFrame:
    return pd.DataFrame({label: per_image(table, levels, metric) for label, levels in cumulative_levels(factors)})


def showcase_images(
    table: pd.DataFrame,
    factors: Sequence[Factor],
    metric: str = "dice",
    min_final: float = 0.85,
    min_step_gain: float = 0.01,
    count: int = 3,
) -> pd.DataFrame:
    path = cumulative_per_image(table, factors, metric)
    gains = path.diff(axis=1).iloc[:, 1:]
    summary = pd.DataFrame(
        {
            "inicio": path.iloc[:, 0],
            "final": path.iloc[:, -1],
            "etapas_que_ajudam": (gains > min_step_gain).sum(axis=1),
            "maior_ganho": gains.idxmax(axis=1),
        }
    )
    summary["ganho"] = summary["final"] - summary["inicio"]
    eligible = summary[summary["final"] >= min_final]
    ranked = eligible.sort_values(["etapas_que_ajudam", "ganho"], ascending=False)
    return ranked.head(count).rename_axis(PairColumn.ID).reset_index()


def typical_image(table: pd.DataFrame, factors: Sequence[Factor], metric: str = "dice") -> str:
    final = per_image(table, all_levels(factors, True), metric)
    return str((final - final.median()).abs().idxmin())
