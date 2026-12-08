"""Parte 4: o pipeline final (Partes 1 -> 2 -> 3) numa máquina de estados, execução em lote e avaliação.

`FINAL_PIPELINE` junta as configurações escolhidas de cada parte; para mudar um parâmetro, altere a constante
de origem (`SELECTED_PREPROCESSING`, `SELECTED_SEGMENTATION` ou `SELECTED_CONFIG`). `overview.py` lista cada
etapa com a técnica, os parâmetros e o motivo da escolha.

    python -m pipeline --subset teste --save-masks
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dataset import Column as PairColumn
from dataset import LocalSource, Progress, isic_subsets, load_valid_pairs, track
from evaluation import MaskEvaluation
from postprocessing import SELECTED_CONFIG
from preprocessing import (
    DEFAULT_SIZE,
    MASK_ON,
    SELECTED_PREPROCESSING,
    PreprocessingConfig,
    RemoveHair,
    Sample,
    SkipHairRemoval,
    Standardize,
)
from segmentation import SELECTED_SEGMENTATION, SegmentationConfig
from state_machine import State, StateMachine

MASK_SUFFIX = "_segmentation.png"
TIME_COLUMN = "tempo_s"
HEIGHT_COLUMN, WIDTH_COLUMN = "altura", "largura"
POOL_CHUNK = 4
SUBSET_NAMES = ("validacao", "teste", "treinamento")


class Resolution(Enum):
    ORIGINAL = "original"
    STANDARDIZED = "padronizada"


def has_foreground(mask: np.ndarray | None) -> bool:
    return mask is not None and bool(np.any(mask))


@dataclass(frozen=True)
class SkipWhenEmpty(State[Sample]):
    inner: State[Sample]

    @property
    def name(self) -> str:
        return self.inner.name

    def execute(self, sample: Sample) -> Sample:
        return self.inner.execute(sample) if has_foreground(sample.mask) else sample


@dataclass(frozen=True)
class PipelineConfig:
    preprocessing: PreprocessingConfig | None = SELECTED_PREPROCESSING
    segmentation: SegmentationConfig = SELECTED_SEGMENTATION
    refinement_stages: tuple[State[Sample], ...] = SELECTED_CONFIG.refinement_stages
    smoother: State[Sample] | None = SELECTED_CONFIG.smoother
    size: int = DEFAULT_SIZE

    def preprocessing_states(self) -> list[State[Sample]]:
        hair = SkipHairRemoval() if self.preprocessing is None else RemoveHair(self.preprocessing)
        return [Standardize(self.size), hair]

    def postprocessing_states(self) -> list[State[Sample]]:
        smoothing = [] if self.smoother is None else [self.smoother]
        return [SkipWhenEmpty(stage) for stage in (*self.refinement_stages, *smoothing)]

    def states(self) -> list[State[Sample]]:
        return [*self.preprocessing_states(), *self.segmentation.states(), *self.postprocessing_states()]

    def machine(self) -> StateMachine[Sample]:
        return StateMachine.linear(self.states(), name="Pipeline integrado")


FINAL_PIPELINE = PipelineConfig()


def read_pair(row: dict) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(row[PairColumn.IMAGE]), cv2.IMREAD_COLOR)
    reference = cv2.imread(str(row[PairColumn.MASK]), cv2.IMREAD_GRAYSCALE)
    return image, ((reference > 0) * MASK_ON).astype(np.uint8)


def restore_resolution(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    height, width = shape[:2]
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def segment(image: np.ndarray, reference: np.ndarray, config: PipelineConfig = FINAL_PIPELINE) -> Sample:
    return config.machine().execute(Sample(image=image, reference=reference))


def evaluation_masks(result: Sample, reference: np.ndarray, resolution: Resolution) -> tuple[np.ndarray, np.ndarray]:
    if resolution is Resolution.STANDARDIZED:
        return result.mask, result.reference
    return restore_resolution(result.mask, reference.shape), reference


def evaluate_pair(
    row: dict,
    config: PipelineConfig = FINAL_PIPELINE,
    resolution: Resolution = Resolution.ORIGINAL,
    masks_dir: Path | None = None,
) -> dict:
    image, reference = read_pair(row)
    start = time.perf_counter()
    result = segment(image, reference, config)
    elapsed = time.perf_counter() - start
    predicted, target = evaluation_masks(result, reference, resolution)
    if masks_dir is not None:
        cv2.imwrite(
            str(Path(masks_dir) / f"{row[PairColumn.ID]}{MASK_SUFFIX}"), restore_resolution(result.mask, image.shape)
        )
    return {
        PairColumn.ID: row[PairColumn.ID],
        HEIGHT_COLUMN: image.shape[0],
        WIDTH_COLUMN: image.shape[1],
        TIME_COLUMN: elapsed,
        **MaskEvaluation.from_masks(predicted, target).as_dict(),
    }


def single_threaded_worker() -> None:
    cv2.setNumThreads(1)


def parallel_map(function, items: Sequence, workers: int = 1, progress: Progress | None = None) -> list:
    if workers <= 1:
        return [function(item) for item in track(items, progress)]
    with ProcessPoolExecutor(workers, initializer=single_threaded_worker) as pool:
        return list(track(pool.map(function, items, chunksize=POOL_CHUNK), progress))


def run_pipeline(
    pairs: pd.DataFrame,
    config: PipelineConfig = FINAL_PIPELINE,
    resolution: Resolution = Resolution.ORIGINAL,
    masks_dir: Path | str | None = None,
    workers: int = 1,
    progress: Progress | None = None,
) -> pd.DataFrame:
    if masks_dir is not None:
        Path(masks_dir).mkdir(parents=True, exist_ok=True)
    task = partial(evaluate_pair, config=config, resolution=resolution, masks_dir=masks_dir and Path(masks_dir))
    return pd.DataFrame(parallel_map(task, pairs.to_dict("records"), workers, progress))


@dataclass(frozen=True)
class TraceFrame:
    name: str
    sample: Sample
    evaluation: MaskEvaluation | None


def trace_pipeline(
    image: np.ndarray, reference: np.ndarray, config: PipelineConfig = FINAL_PIPELINE
) -> list[TraceFrame]:
    start = Sample(image=image, reference=reference)
    frames = [TraceFrame("Imagem original", start, None)]
    for step in config.machine().steps(start):
        sample = step.context
        evaluation = MaskEvaluation.from_masks(sample.mask, sample.reference) if sample.mask is not None else None
        frames.append(TraceFrame(step.name, sample, evaluation))
    return frames


def load_subset(data_dir: Path | str, subset: str, progress: Progress | None = None) -> pd.DataFrame:
    flags = {"validation": subset == "validacao", "test": subset == "teste", "training": subset == "treinamento"}
    return load_valid_pairs(LocalSource(data_dir), isic_subsets(**flags), progress)


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline integrado de segmentação de lesões (ISIC 2018)")
    parser.add_argument("--data", type=Path, default=Path("dados"))
    parser.add_argument("--subset", choices=SUBSET_NAMES, default="validacao")
    parser.add_argument("--output", type=Path, default=Path("integration_results"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resolution", choices=[r.value for r in Resolution], default=Resolution.ORIGINAL.value)
    parser.add_argument("--save-masks", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    arguments = parse_arguments(argv)
    pairs = load_subset(arguments.data, arguments.subset)
    masks_dir = arguments.data / "pipeline_masks" / arguments.subset if arguments.save_masks else None
    table = run_pipeline(pairs, FINAL_PIPELINE, Resolution(arguments.resolution), masks_dir, arguments.workers)
    arguments.output.mkdir(parents=True, exist_ok=True)
    destination = arguments.output / f"pipeline_{arguments.subset}.csv"
    table.to_csv(destination, index=False)
    print(f"{len(table)} imagens -> {destination} | dice medio {table['dice'].mean():.4f}")
    return table


if __name__ == "__main__":
    main()


def pair_row(pairs: pd.DataFrame, image_id: str) -> dict:
    return pairs.set_index(PairColumn.ID).loc[image_id].to_dict() | {PairColumn.ID: image_id}


def trace_image(pairs: pd.DataFrame, image_id: str, config: PipelineConfig = FINAL_PIPELINE) -> list[TraceFrame]:
    return trace_pipeline(*read_pair(pair_row(pairs, image_id)), config)


def overlay_cases(
    pairs: pd.DataFrame, image_ids: Sequence[str], titles: Sequence[str], config: PipelineConfig = FINAL_PIPELINE
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    cases = []
    for image_id, title in zip(image_ids, titles):
        image, reference = read_pair(pair_row(pairs, image_id))
        predicted = restore_resolution(segment(image, reference, config).mask, image.shape)
        cases.append((title, image, predicted, reference))
    return cases
