"""Parte 4: leitura e padronização dos CSVs de sensibilidade das Partes 1 a 3 numa única tabela."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

PREPROCESSING_DIR = "resultados_preprocessamento"
SEGMENTATION_DIR = "resultados_segmentacao"
POSTPROCESSING_DIR = "resultados_posprocessamento"

PART_COLUMN, STAGE_COLUMN, PARAMETER_COLUMN, VALUE_COLUMN = "parte", "etapa", "parametro", "valor"
METRIC_COLUMN, MEAN_COLUMN, STD_COLUMN, N_COLUMN = "metrica", "media", "desvio", "n"
SELECTED_COLUMN = "selecionado"
OUTPUT_COLUMNS = (
    PART_COLUMN,
    STAGE_COLUMN,
    PARAMETER_COLUMN,
    VALUE_COLUMN,
    METRIC_COLUMN,
    MEAN_COLUMN,
    STD_COLUMN,
    N_COLUMN,
    SELECTED_COLUMN,
)

PREPROCESSING_METRICS = ("SSIM", "Dice_pelos")
PREPROCESSING_SELECTED = {
    "kernel_size": "9",
    "threshold": "40",
    "radius": "1",
    "formato": "rect",
    "metodo": "navier_stokes",
}

SEGMENTATION_BASES = {
    "otsu": {"metodo": "otsu", "canal": "S", "filtro": "gaussiano", "param": "8", "vinheta": "True", "tolerancia": "0"},
    "crescimento": {
        "metodo": "crescimento",
        "canal": "B",
        "filtro": "gaussiano",
        "param": "8",
        "vinheta": "False",
        "tolerancia": "48",
    },
}
SEGMENTATION_VARIED = {
    "otsu": ("canal", "param", "vinheta"),
    "crescimento": ("canal", "param", "vinheta", "tolerancia"),
}

MORPHOLOGY_BASE = {"formato": "elipse", "ordem": "abrir_fechar", "criterio": "central", "k": "9"}
SELECTED_SMOOTHING = ("fourier", "8")


def summarize_groups(
    table: pd.DataFrame, parameter: str, metric: str, labels: Mapping[str, str], selected: str | None
) -> pd.DataFrame:
    grouped = table.groupby(parameter)[metric].agg(["mean", "std", "size"]).reset_index()
    return pd.DataFrame(
        {
            **labels,
            PARAMETER_COLUMN: parameter,
            VALUE_COLUMN: grouped[parameter].astype(str),
            METRIC_COLUMN: metric,
            MEAN_COLUMN: grouped["mean"],
            STD_COLUMN: grouped["std"],
            N_COLUMN: grouped["size"],
            SELECTED_COLUMN: grouped[parameter].astype(str) == selected,
        }
    )


def as_text(table: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return table.assign(**{column: table[column].astype(str) for column in columns})


def one_at_a_time(table: pd.DataFrame, base: Mapping[str, str], parameter: str) -> pd.DataFrame:
    mask = pd.Series(True, index=table.index)
    for column, value in base.items():
        if column != parameter:
            mask &= table[column] == value
    return table[mask]


def preprocessing_sensitivity(results: Path) -> pd.DataFrame:
    raw = pd.read_csv(results / PREPROCESSING_DIR / "sensibilidade_parametros.csv")
    table = as_text(raw[["parametro", "valor", *PREPROCESSING_METRICS]], ["valor"])
    labels = {PART_COLUMN: "1", STAGE_COLUMN: "remocao de pelos"}
    frames = [
        summarize_groups(group.rename(columns={"valor": name}), name, metric, labels, PREPROCESSING_SELECTED.get(name))
        for name, group in table.groupby("parametro")
        for metric in PREPROCESSING_METRICS
    ]
    return pd.concat(frames, ignore_index=True)


def segmentation_table(results: Path) -> pd.DataFrame:
    files = ("experimentos.csv", "experimentos_extra.csv")
    table = pd.concat([pd.read_csv(results / SEGMENTATION_DIR / name) for name in files], ignore_index=True)
    columns = ["metodo", "canal", "filtro", "param", "vinheta", "tolerancia"]
    table = table.assign(param=table["param"].map(lambda value: f"{float(value):g}"))
    return as_text(table, columns).drop_duplicates(["id", *columns])


def segmentation_sensitivity(results: Path, metric: str = "dice") -> pd.DataFrame:
    table = segmentation_table(results)
    frames = []
    for method, base in SEGMENTATION_BASES.items():
        labels = {PART_COLUMN: "2", STAGE_COLUMN: f"segmentacao ({method})"}
        for parameter in SEGMENTATION_VARIED[method]:
            subset = one_at_a_time(table, base, parameter)
            if not subset.empty:
                frames.append(summarize_groups(subset, parameter, metric, labels, base[parameter]))
    return pd.concat(frames, ignore_index=True)


def aggregated_rows(
    table: pd.DataFrame, parameter: str, labels: Mapping[str, str], selected: str | None, metric: str = "dice"
) -> pd.DataFrame:
    values = table[parameter].astype(str)
    return pd.DataFrame(
        {
            **labels,
            PARAMETER_COLUMN: parameter,
            VALUE_COLUMN: values,
            METRIC_COLUMN: metric,
            MEAN_COLUMN: table[metric].to_numpy(),
            STD_COLUMN: float("nan"),
            N_COLUMN: float("nan"),
            SELECTED_COLUMN: values == selected,
        }
    )


def postprocessing_sensitivity(results: Path) -> pd.DataFrame:
    folder = results / POSTPROCESSING_DIR
    morphology = as_text(pd.read_csv(folder / "sensibilidade_morfologia.csv"), ["k"])
    open_close = pd.read_csv(folder / "sensibilidade_abertura_fechamento.csv")
    smoothing = as_text(pd.read_csv(folder / "suavizacao_resumo.csv"), ["param"])
    refinement = {PART_COLUMN: "3", STAGE_COLUMN: "refinamento"}
    frames = [
        aggregated_rows(one_at_a_time(morphology, MORPHOLOGY_BASE, "k"), "k", refinement, MORPHOLOGY_BASE["k"]),
        aggregated_rows(one_at_a_time(morphology, MORPHOLOGY_BASE, "formato"), "formato", refinement, "elipse"),
        aggregated_rows(open_close[open_close["k_fechamento"] == 0], "k_abertura", refinement, None),
        aggregated_rows(open_close[open_close["k_abertura"] == 0], "k_fechamento", refinement, None),
    ]
    for technique, group in smoothing[smoothing["tecnica"] != "refinada"].groupby("tecnica"):
        labels = {PART_COLUMN: "3", STAGE_COLUMN: "suavizacao do contorno"}
        selected = SELECTED_SMOOTHING[1] if technique == SELECTED_SMOOTHING[0] else None
        frames.append(aggregated_rows(group.rename(columns={"param": technique}), technique, labels, selected))
    return pd.concat(frames, ignore_index=True)


def consolidate(results: Path | str = Path(".")) -> pd.DataFrame:
    root = Path(results)
    tables = [preprocessing_sensitivity(root), segmentation_sensitivity(root), postprocessing_sensitivity(root)]
    return pd.concat(tables, ignore_index=True)[list(OUTPUT_COLUMNS)]


def numeric_order(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric if numeric.notna().all() else values.rank(method="dense")


def panels(table: pd.DataFrame) -> list[tuple[tuple[str, str, str], pd.DataFrame]]:
    keys = [PART_COLUMN, STAGE_COLUMN, PARAMETER_COLUMN, METRIC_COLUMN]
    groups = []
    for (part, stage, parameter, metric), group in table.groupby(keys, sort=False):
        ordered = group.assign(_order=numeric_order(group[VALUE_COLUMN])).sort_values("_order").drop(columns="_order")
        groups.append(((f"Parte {part}: {stage}", parameter, metric), ordered))
    return groups


def sensitivity_ranges(table: pd.DataFrame) -> pd.DataFrame:
    keys = [PART_COLUMN, STAGE_COLUMN, PARAMETER_COLUMN, METRIC_COLUMN]
    ranges = table.groupby(keys, sort=False)[MEAN_COLUMN].agg(minimo="min", maximo="max").reset_index()
    ranges["amplitude"] = ranges["maximo"] - ranges["minimo"]
    return ranges.sort_values("amplitude", ascending=False, ignore_index=True)
