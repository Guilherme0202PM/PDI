"""Infraestrutura comum dos experimentos das Partes 2 e 3.

Um experimento é uma máquina de estados com as fases PREPARAR -> EXECUTAR -> AGREGAR -> SALVAR -> PLOTAR
(ou PREPARAR -> CARREGAR -> PLOTAR, que só relê os CSVs já salvos e refaz as figuras). Cada experimento
implementa apenas as fases que mudam:

    class MeuExperimento(Experiment):
        name, title = "meu", "Meu experimento"

        def execute(self, context):
            tabela = evaluate_machine(context.data.samples, MINHA_MAQUINA)
            return context.with_tables({"meu.csv": tabela})

    run_experiment(MeuExperimento, DATA, Path("resultados"), rerun=True)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path
from typing import Any, ClassVar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset import Column as PairColumn
from dataset import PreprocessedCache, Progress, Version, track
from evaluation import ALL_METRICS, BASIC_METRICS
from preprocessing import Sample
from state_machine import State, StateMachine

FIGURE_DPI = 150  # resolução dos arquivos de figura
LAYOUT_DPI = 100  # dpi usado para calcular o layout, para que a figura não dependa da configuração de tela
DICE_COLUMN = "dice"


# ----------------------------------------------------------------------------
# Ciclo de vida do experimento (máquina de estados)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentContext:
    data: Any  # normalmente um `SampleSet`
    output: Path
    replot: bool = False
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    def with_tables(self, new_tables: dict[str, pd.DataFrame]) -> ExperimentContext:
        return replace(self, tables={**self.tables, **new_tables})


@dataclass(frozen=True)
class Phase(State[ExperimentContext]):
    label: str
    action: Callable[[ExperimentContext], ExperimentContext | None]

    @property
    def name(self) -> str:
        return self.label

    def execute(self, context: ExperimentContext) -> ExperimentContext:
        result = self.action(context)
        return context if result is None else result


class PhaseName:
    PREPARE, EXECUTE, AGGREGATE, SAVE, LOAD, PLOT = "PREPARAR", "EXECUTAR", "AGREGAR", "SALVAR", "CARREGAR", "PLOTAR"


def replot_only(context: ExperimentContext) -> bool:
    return context.replot


class Experiment(ABC):
    name: ClassVar[str]  # identificador do experimento
    title: ClassVar[str]
    plot_files: ClassVar[tuple[str, ...]] = ()  # CSVs lidos quando só se refazem as figuras

    def __init__(self, data: Any, output: Path):
        self.data, self.output = data, Path(output)

    def run(self, replot: bool = False) -> ExperimentContext:
        context = ExperimentContext(self.data, self.output, replot)
        return self.machine().validate().execute(context)

    def machine(self) -> StateMachine[ExperimentContext]:
        m = StateMachine(f"Experimento {self.name}")
        prepare = m.add_state(Phase(PhaseName.PREPARE, self.prepare), initial=True)
        load = m.add_state(Phase(PhaseName.LOAD, self.load))
        execute = m.add_state(Phase(PhaseName.EXECUTE, self.execute))
        aggregate = m.add_state(Phase(PhaseName.AGGREGATE, self.aggregate))
        save = m.add_state(Phase(PhaseName.SAVE, self.save))
        plot = m.add_state(Phase(PhaseName.PLOT, self.plot), final=True)
        m.add_transition(prepare, load, replot_only)
        m.add_transition(prepare, execute)
        m.add_transition(execute, aggregate).add_transition(aggregate, save)
        m.add_transition(save, plot).add_transition(load, plot)
        return m

    def prepare(self, context: ExperimentContext) -> None:
        context.output.mkdir(parents=True, exist_ok=True)
        print(f"{self.title}")

    def load(self, context: ExperimentContext) -> ExperimentContext:
        return context.with_tables({file: pd.read_csv(context.output / file) for file in self.plot_files})

    @abstractmethod
    def execute(self, context: ExperimentContext) -> ExperimentContext: ...

    def aggregate(self, context: ExperimentContext) -> ExperimentContext:
        return context

    def save(self, context: ExperimentContext) -> None:
        for file, table in context.tables.items():
            table.to_csv(context.output / file, index=False)

    def plot(self, context: ExperimentContext) -> None:
        """Por padrão, o experimento não gera figura."""


def can_replot(experiment_class: type[Experiment], output: Path) -> bool:
    """Há CSVs salvos de todos os arquivos que o experimento relê para refazer as figuras."""
    files = experiment_class.plot_files
    return bool(files) and all((Path(output) / file).exists() for file in files)


def run_experiment(
    experiment_class: type[Experiment], data: Any, output: Path | str, rerun: bool = False
) -> ExperimentContext:
    """Roda o experimento. Sem `rerun`, reaproveita os CSVs já salvos e só refaz as figuras."""
    replot = can_replot(experiment_class, Path(output)) and not rerun
    return experiment_class(data, Path(output)).run(replot=replot)


def save_figure(figure: plt.Figure, path: Path, dpi: int = FIGURE_DPI, crop: bool = False) -> None:
    """Grava a figura e a fecha. `crop` corta as margens em branco (`bbox_inches="tight"`)."""
    figure.set_dpi(LAYOUT_DPI)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi, bbox_inches="tight" if crop else None)
    plt.close(figure)


# ----------------------------------------------------------------------------
# Amostras em cache e avaliação em lote
# ----------------------------------------------------------------------------
class SampleSet:
    """Imagens de um conjunto (já processadas e guardadas no cache) como `Sample`s prontas para a avaliação."""

    def __init__(self, cache: PreprocessedCache, subset: str, ids: Sequence[str], mask_version: Version | None = None):
        self.cache, self.subset, self.ids, self.mask_version = cache, subset, list(ids), mask_version
        self._arrays: dict[Version, dict[str, np.ndarray]] = {}

    def read(self, version: Version) -> dict[str, np.ndarray]:
        """Uma versão de todas as imagens, lida do disco uma só vez."""
        if version not in self._arrays:
            self._arrays[version] = {i: self.cache.read(self.subset, i, version) for i in self.ids}
        return self._arrays[version]

    @property
    def images(self) -> dict[str, np.ndarray]:
        return self.read(Version.HAIRLESS)

    @property
    def references(self) -> dict[str, np.ndarray]:
        return self.read(Version.REFERENCE)

    def build(self, image_version: Version, mask_version: Version | None = None) -> dict[str, Sample]:
        images, references = self.read(image_version), self.references
        masks = self.read(mask_version) if mask_version else {}
        return {i: Sample(image=images[i], reference=references[i], mask=masks.get(i)) for i in self.ids}

    @cached_property
    def samples(self) -> dict[str, Sample]:
        """Amostras com a imagem sem pelos e, se houver, a máscara de partida (`mask_version`)."""
        return self.build(Version.HAIRLESS, self.mask_version)

    def evaluate(self, machine: StateMachine[Sample], metrics: Sequence[str] = BASIC_METRICS) -> pd.DataFrame:
        return evaluate_machine(self.samples, machine, metrics)

    def dice_per_image(self, machine: StateMachine[Sample]) -> pd.Series:
        return self.evaluate(machine).set_index(PairColumn.ID)[DICE_COLUMN]


@dataclass(frozen=True)
class Candidate:
    """Uma máquina a ser avaliada e as colunas que a identificam na tabela de resultados."""

    machine: StateMachine[Sample]
    labels: Mapping[str, Any] = field(default_factory=dict)


Scorer = Callable[[Any, Sample, Sample], Mapping[str, Any]]  # (chave, amostra de entrada, resultado) -> colunas
Labeler = Callable[[Any], Mapping[str, Any]]  # chave da amostra -> colunas que a identificam


def _segmentation_score(metrics: Sequence[str], key: Any, sample: Sample, result: Sample) -> Mapping[str, Any]:
    """Pontuação padrão: métricas de segmentação do resultado contra a referência da amostra."""
    return result.metrics().as_dict(metrics)


def _id_label(key: Any) -> Mapping[str, Any]:
    """Rótulo padrão: a chave da amostra é o identificador da imagem."""
    return {PairColumn.ID: key}


def _evaluation_row(
    key: Any, sample: Sample, candidate: Candidate, time_column: str | None, score: Scorer, label: Labeler
) -> dict[str, Any]:
    start = time.perf_counter()
    result = candidate.machine.execute(sample)
    elapsed = {} if time_column is None else {time_column: time.perf_counter() - start}
    return {**label(key), **candidate.labels, **elapsed, **score(key, sample, result)}


def evaluate_candidates(
    samples: Mapping[Any, Sample],
    candidates: Sequence[Candidate],
    metrics: Sequence[str] = ALL_METRICS,
    time_column: str | None = None,
    progress: Progress | None = None,
    score: Scorer | None = None,
    label: Labeler | None = None,
) -> pd.DataFrame:
    """Uma linha por (amostra, candidato), amostra a amostra: rótulos, tempo (opcional) e pontuação.

    Por padrão a chave é o `id` da imagem e a pontuação são as métricas de segmentação. Para outros
    experimentos, `label(chave)` dá as colunas que identificam a amostra (a chave pode ser uma tupla) e
    `score(chave, amostra, resultado)` calcula as colunas de resultado. O tempo medido é só o da execução
    da máquina, sem a pontuação.
    """
    score = score or partial(_segmentation_score, metrics)
    rows = [
        _evaluation_row(key, sample, candidate, time_column, score, label or _id_label)
        for key, sample in track(samples.items(), progress)
        for candidate in candidates
    ]
    return pd.DataFrame(rows)


def evaluate_machine(
    samples: Mapping[str, Sample], machine: StateMachine[Sample], metrics: Sequence[str] = BASIC_METRICS
) -> pd.DataFrame:
    return evaluate_candidates(samples, [Candidate(machine)], metrics)
