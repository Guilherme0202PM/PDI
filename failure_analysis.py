"""Parte 4: características por imagem (contraste, área, borda, pelos, vinheta), categorias de falha e correlações."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

import cv2
import numpy as np
import pandas as pd

from dataset import Column as PairColumn
from dataset import Progress
from evaluation import JACCARD_THRESHOLD
from pipeline import parallel_map, read_pair
from preprocessing import SELECTED_PREPROCESSING, RemoveHair, standardize_image
from segmentation import vignette_mask
from statistical_analysis import spearman_table

RING_WIDTH_FRACTION = 0.05
WRONG_REGION_DICE = 0.1
OVER_SEGMENTATION_RATIO = 1.5
UNDER_SEGMENTATION_RATIO = 1 / OVER_SEGMENTATION_RATIO
QUANTILE_BINS = 4
CATEGORY_COLUMN = "categoria"
AREA_RATIO_COLUMN = "razao_area"

FEATURE_COLUMNS = {
    "lesion_fraction": "fracao_lesao",
    "touches_border": "toca_borda",
    "hair_fraction": "fracao_pelos",
    "contrast": "contraste_lab",
    "vignette_fraction": "fracao_vinheta",
}


class Failure(Enum):
    SUCCESS = "sucesso"
    EMPTY = "mascara vazia"
    WRONG_REGION = "regiao errada"
    OVER = "supersegmentacao"
    UNDER = "subsegmentacao"
    BOUNDARY = "contorno impreciso"


def reference_touches_border(reference: np.ndarray) -> bool:
    lesion = reference > 0
    return bool(lesion[0].any() or lesion[-1].any() or lesion[:, 0].any() or lesion[:, -1].any())


def surrounding_ring(lesion: np.ndarray) -> np.ndarray:
    width = max(1, int(RING_WIDTH_FRACTION * max(lesion.shape)))
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    return cv2.dilate(lesion.astype(np.uint8), element).astype(bool) & ~lesion


def lab_contrast(image: np.ndarray, reference: np.ndarray) -> float:
    lesion = reference > 0
    ring = surrounding_ring(lesion)
    if not lesion.any() or not ring.any():
        return float("nan")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float64)
    return float(np.linalg.norm(lab[lesion].mean(axis=0) - lab[ring].mean(axis=0)))


def image_features(row: dict) -> dict:
    image, reference = read_pair(row)
    standardized = standardize_image(image, SELECTED_PREPROCESSING.size)
    small_reference = cv2.resize(reference, standardized.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    hair = RemoveHair(SELECTED_PREPROCESSING).detect(standardized)
    features = {
        "lesion_fraction": float(np.mean(reference > 0)),
        "touches_border": reference_touches_border(reference),
        "hair_fraction": float(np.mean(hair > 0)),
        "contrast": lab_contrast(standardized, small_reference),
        "vignette_fraction": float(np.mean(vignette_mask(standardized) > 0)),
    }
    return {PairColumn.ID: row[PairColumn.ID], **{FEATURE_COLUMNS[k]: v for k, v in features.items()}}


def compute_features(pairs: pd.DataFrame, workers: int = 1, progress: Progress | None = None) -> pd.DataFrame:
    return pd.DataFrame(parallel_map(image_features, pairs.to_dict("records"), workers, progress))


def area_ratio(table: pd.DataFrame) -> pd.Series:
    predicted = table["vp"] + table["fp"]
    reference = (table["vp"] + table["fn"]).replace(0, np.nan)
    return predicted / reference


def classify(row: pd.Series) -> Failure:
    if row["jaccard"] >= JACCARD_THRESHOLD:
        return Failure.SUCCESS
    if row["vp"] + row["fp"] == 0:
        return Failure.EMPTY
    if row["dice"] < WRONG_REGION_DICE:
        return Failure.WRONG_REGION
    if row[AREA_RATIO_COLUMN] > OVER_SEGMENTATION_RATIO:
        return Failure.OVER
    if row[AREA_RATIO_COLUMN] < UNDER_SEGMENTATION_RATIO:
        return Failure.UNDER
    return Failure.BOUNDARY


def categorize(table: pd.DataFrame) -> pd.DataFrame:
    result = table.assign(**{AREA_RATIO_COLUMN: area_ratio(table)})
    return result.assign(**{CATEGORY_COLUMN: result.apply(lambda row: classify(row).value, axis=1)})


def category_summary(table: pd.DataFrame) -> pd.DataFrame:
    grouped = table.groupby(CATEGORY_COLUMN)
    summary = grouped.agg(n=("dice", "size"), dice_medio=("dice", "mean"), hd95_rel_medio=("hd95_rel", "mean"))
    summary["proporcao"] = summary["n"] / summary["n"].sum()
    return summary.sort_values("n", ascending=False).reset_index()


def feature_correlations(table: pd.DataFrame, metric: str = "dice") -> pd.DataFrame:
    numeric = [column for column in FEATURE_COLUMNS.values() if column in table]
    return spearman_table(table.assign(**{c: table[c].astype(float) for c in numeric}), numeric, metric)


def binned_summary(table: pd.DataFrame, feature: str, metric: str = "dice", bins: int = QUANTILE_BINS) -> pd.DataFrame:
    values = table[feature]
    groups = values if values.dtype == bool else pd.qcut(values, bins, duplicates="drop")
    summary = table.groupby(groups, observed=True)[metric].agg(n="size", media="mean", desvio="std", mediana="median")
    return summary.reset_index().rename(columns={feature: "faixa"}).assign(variavel=feature)


def binned_summaries(table: pd.DataFrame, metric: str = "dice") -> pd.DataFrame:
    tables = [binned_summary(table, f, metric) for f in FEATURE_COLUMNS.values() if f in table]
    combined = pd.concat(tables, ignore_index=True)
    combined["faixa"] = combined["faixa"].astype(str)
    return combined


def worst_cases(table: pd.DataFrame, n: int = 8, metric: str = "dice") -> pd.DataFrame:
    return table.nsmallest(n, metric).reset_index(drop=True)


def failure_table(metrics: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    return categorize(metrics.merge(features, on=PairColumn.ID, how="left"))


def category_by_feature(table: pd.DataFrame, features: Sequence[str] = tuple(FEATURE_COLUMNS.values())) -> pd.DataFrame:
    present = [feature for feature in features if feature in table]
    return table.groupby(CATEGORY_COLUMN)[present].mean().reset_index()


PROFILE_QUANTILE = 0.25
ARTIFACT_QUANTILE = 0.1
VISIBLE_VIGNETTE_FRACTION = 0.2


def condition_masks(table: pd.DataFrame, quantile: float = PROFILE_QUANTILE) -> dict[str, pd.Series]:
    lesion, hair = table[FEATURE_COLUMNS["lesion_fraction"]], table[FEATURE_COLUMNS["hair_fraction"]]
    contrast, vignette = table[FEATURE_COLUMNS["contrast"]], table[FEATURE_COLUMNS["vignette_fraction"]]
    return {
        "lesao pequena": lesion <= lesion.quantile(quantile),
        "lesao grande": lesion >= lesion.quantile(1 - quantile),
        "muitos pelos": hair >= hair.quantile(1 - ARTIFACT_QUANTILE),
        "baixo contraste": contrast <= contrast.quantile(quantile),
        "toca a borda": table[FEATURE_COLUMNS["touches_border"]].astype(bool),
        "vinheta escura": vignette >= VISIBLE_VIGNETTE_FRACTION,
    }


def best_by_condition(table: pd.DataFrame, metric: str = "dice") -> pd.DataFrame:
    rows, used = [], set()
    for condition, mask in condition_masks(table).items():
        candidates = table[mask & ~table[PairColumn.ID].isin(used)]
        if candidates.empty:
            continue
        best = candidates.loc[candidates[metric].idxmax()]
        used.add(best[PairColumn.ID])
        rows.append(
            {
                "condicao": condition,
                "n_condicao": int(mask.sum()),
                "dice_medio_condicao": table.loc[mask, metric].mean(),
                **best.to_dict(),
            }
        )
    return pd.DataFrame(rows)
