from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import matplotlib
import pandas as pd

from ablation import (
    ALL_ON_LABEL,
    CONFIG_COLUMN,
    METHOD_COLUMN,
    all_levels,
    comparison_set,
    configuration_ranking,
    contributions,
    cumulative_path,
    factor_columns,
    per_image,
    run_ablation,
)
from consolidation import consolidate, sensitivity_ranges
from dataset import Column as PairColumn
from dataset import Progress
from evaluation import JACCARD_THRESHOLD
from experiment import Experiment, ExperimentContext, run_experiment, save_figure
from failure_analysis import (
    CATEGORY_COLUMN,
    binned_summaries,
    category_by_feature,
    category_summary,
    compute_features,
    failure_table,
    feature_correlations,
    worst_cases,
)
from pipeline import FINAL_PIPELINE, Resolution, load_subset, read_pair, restore_resolution, run_pipeline, segment
from plots import (
    plot_boxplot,
    plot_categories,
    plot_contributions,
    plot_critical_difference,
    plot_ecdf,
    plot_error_gallery,
    plot_feature_bins,
    plot_paired_slopes,
    plot_sensitivity_panels,
    plot_waterfall,
)
from statistical_analysis import (
    SEED,
    FriedmanResult,
    averaging_comparison,
    describe,
    equivalent_groups,
    friedman_nemenyi,
    paired_test,
    pass_rate,
)

SUBSET_FILES = {"validacao": "validation", "teste": "test", "treinamento": "training"}
REPORT_METRICS = (
    "dice",
    "jaccard",
    "jaccard_limiar",
    "precisao",
    "sensibilidade",
    "especificidade",
    "acuracia",
    "taxa_fp",
    "taxa_fn",
    "hd95",
    "hd95_rel",
)
AVERAGED_METRICS = ("dice", "jaccard", "precisao", "sensibilidade", "especificidade", "taxa_fp", "taxa_fn")
SUBSET_COLUMN = "conjunto"
DEVELOPMENT_SUBSET, FINAL_SUBSET = "validacao", "teste"
FLOAT_PRECISION = "%.6g"
WORST_CASES = 8
SLOPE_FACTORS = 2
DEFAULT_OUTPUT = Path("integration_results")
TRACKED_PACKAGES = ("numpy", "opencv-python", "opencv-python-headless", "pandas", "scipy", "matplotlib", "manim")


def subset_file(prefix: str, subset: str, extension: str = "csv") -> str:
    return f"{prefix}_{SUBSET_FILES[subset]}.{extension}"


@dataclass(frozen=True)
class IntegrationData:
    pairs: dict[str, pd.DataFrame]
    development_subset: str = DEVELOPMENT_SUBSET
    final_subset: str = FINAL_SUBSET
    workers: int = 1
    progress: Progress | None = field(default=None, compare=False)

    @property
    def development(self) -> pd.DataFrame:
        return self.pairs[self.development_subset]

    @property
    def final(self) -> pd.DataFrame:
        return self.pairs[self.final_subset]


def save_tables(context: ExperimentContext) -> None:
    for file, table in context.tables.items():
        table.to_csv(context.output / file, index=False, float_format=FLOAT_PRECISION)


class FinalPipelineExperiment(Experiment):
    name, title = "pipeline", "Pipeline integrado: avaliação no tamanho original"

    subsets = (DEVELOPMENT_SUBSET, FINAL_SUBSET)
    plot_files = tuple(subset_file("pipeline", subset) for subset in subsets)

    def execute(self, context: ExperimentContext) -> ExperimentContext:
        tables = {
            subset_file("pipeline", subset): run_pipeline(
                self.data.pairs[subset],
                FINAL_PIPELINE,
                Resolution.ORIGINAL,
                workers=self.data.workers,
                progress=self.data.progress,
            ).assign(**{SUBSET_COLUMN: subset})
            for subset in self.subsets
        }
        return context.with_tables(tables)

    def aggregate(self, context: ExperimentContext) -> ExperimentContext:
        combined = self.combined(context)
        summary = describe(combined, REPORT_METRICS, by=[SUBSET_COLUMN])
        averages = pd.concat(
            [
                averaging_comparison(group, AVERAGED_METRICS).assign(**{SUBSET_COLUMN: name})
                for name, group in combined.groupby(SUBSET_COLUMN, sort=False)
            ],
            ignore_index=True,
        )
        rates = combined.groupby(SUBSET_COLUMN, sort=False)["jaccard"].apply(pass_rate).rename("taxa_aprovacao")
        return context.with_tables(
            {"summary.csv": summary, "averaging.csv": averages, "pass_rate.csv": rates.reset_index()}
        )

    def combined(self, context: ExperimentContext) -> pd.DataFrame:
        return pd.concat([context.tables[file] for file in self.plot_files], ignore_index=True)

    def save(self, context: ExperimentContext) -> None:
        save_tables(context)

    def plot(self, context: ExperimentContext) -> None:
        combined = self.combined(context)
        title = "Pipeline integrado: distribuição do Jaccard por conjunto"
        save_figure(
            plot_ecdf(combined, "jaccard", SUBSET_COLUMN, JACCARD_THRESHOLD, title), context.output / "ecdf_jaccard.png"
        )
        save_figure(
            plot_ecdf(combined, "dice", SUBSET_COLUMN, title="Pipeline integrado: Dice"),
            context.output / "ecdf_dice.png",
        )
        long = combined.melt(
            id_vars=[SUBSET_COLUMN],
            value_vars=["dice", "jaccard", "precisao", "sensibilidade"],
            var_name="metrica",
            value_name="valor",
        )
        final = long[long[SUBSET_COLUMN] == self.data.final_subset]
        figure = plot_boxplot(final, "valor", "metrica", f"Métricas no conjunto {self.data.final_subset}")
        save_figure(figure, context.output / "boxplot_metrics.png")


class AblationExperiment(Experiment):
    name, title = "ablation", "Contribuição de cada etapa (todas as combinações liga/desliga)"
    plot_files = ("ablation.csv", "contributions.csv", "cumulative_path.csv", "friedman_ranks.csv", "friedman.csv")

    def execute(self, context: ExperimentContext) -> ExperimentContext:
        table = run_ablation(self.data.development, workers=self.data.workers, progress=self.data.progress)
        return context.with_tables({"ablation.csv": table})

    def aggregate(self, context: ExperimentContext) -> ExperimentContext:
        table = context.tables["ablation.csv"]
        factors = factor_columns()
        contribution, paths, ranks, tests = [], [], [], []
        for method, method_factors in factors.items():
            subset = table[table[METHOD_COLUMN] == method]
            contribution.append(contributions(subset, method_factors).assign(**{METHOD_COLUMN: method}))
            paths.append(cumulative_path(subset, method_factors).assign(**{METHOD_COLUMN: method}))
            result = friedman_nemenyi(comparison_set(subset, method, method_factors), CONFIG_COLUMN, "dice")
            ranks.append(
                result.average_ranks.rename("rank_medio")
                .rename_axis(CONFIG_COLUMN)
                .reset_index()
                .assign(**{METHOD_COLUMN: method})
            )
            tests.append(
                {
                    METHOD_COLUMN: method,
                    "chi2": result.statistic,
                    "p_valor": result.p_value,
                    "cd": result.critical_difference,
                    "n": result.n_images,
                    "k": result.n_configurations,
                }
            )
        return context.with_tables(
            {
                "contributions.csv": pd.concat(contribution, ignore_index=True),
                "cumulative_path.csv": pd.concat(paths, ignore_index=True),
                "friedman_ranks.csv": pd.concat(ranks, ignore_index=True),
                "friedman.csv": pd.DataFrame(tests),
                "configuration_ranking.csv": configuration_ranking(table),
                "method_comparison.csv": self.method_comparison(table, factors),
            }
        )

    @staticmethod
    def method_comparison(table: pd.DataFrame, factors: dict) -> pd.DataFrame:
        full = {
            method: per_image(table[table[METHOD_COLUMN] == method], all_levels(f, True), "dice")
            for method, f in factors.items()
        }
        test = paired_test(full["otsu"], full["crescimento"])
        return pd.DataFrame([{"comparacao": "otsu - crescimento (pipeline completo)", **test.as_dict()}])

    def save(self, context: ExperimentContext) -> None:
        save_tables(context)

    def plot(self, context: ExperimentContext) -> None:
        table, factors = context.tables["ablation.csv"], factor_columns()
        for method, method_factors in factors.items():
            self.plot_method(context, table[table[METHOD_COLUMN] == method], method, method_factors)
        complete = table[table[CONFIG_COLUMN].isin([ALL_ON_LABEL, "nenhuma etapa"])]
        series = complete.assign(serie=complete[METHOD_COLUMN] + " | " + complete[CONFIG_COLUMN])
        figure = plot_ecdf(series, "jaccard", "serie", JACCARD_THRESHOLD, "Pipeline completo x nenhuma etapa")
        save_figure(figure, context.output / "ecdf_full_vs_none.png")

    def plot_method(self, context: ExperimentContext, table: pd.DataFrame, method: str, factors: list) -> None:
        output = context.output
        path = context.tables["cumulative_path.csv"]
        save_figure(
            plot_waterfall(path[path[METHOD_COLUMN] == method], f"Dice acumulado etapa a etapa ({method})"),
            output / f"waterfall_{method}.png",
        )
        contribution = context.tables["contributions.csv"]
        contribution = contribution[contribution[METHOD_COLUMN] == method]
        for kind, slug in (
            ("remover do completo", "leave_one_out"),
            ("efeito principal", "main_effect"),
            ("adicionar ao vazio", "add_one_in"),
        ):
            figure = plot_contributions(contribution[contribution["analise"] == kind], f"{kind} ({method})")
            save_figure(figure, output / f"contribution_{slug}_{method}.png")
        self.plot_cd(context, method)
        leave_one_out = contribution[contribution["analise"] == "remover do completo"]
        strongest = leave_one_out.reindex(leave_one_out["delta_medio"].abs().sort_values(ascending=False).index)
        full = all_levels(factors, True)
        for label in strongest["etapa"].head(SLOPE_FACTORS):
            factor = next(f for f in factors if f.label == label)
            before = per_image(table, {**full, factor.column: False}, "dice")
            after = per_image(table, full, "dice")
            figure = plot_paired_slopes(
                before, after, (f"sem {label.lower()}", "completo"), title=f"{label} ({method})"
            )
            save_figure(figure, output / f"slopes_{factor.column}_{method}.png")

    @staticmethod
    def plot_cd(context: ExperimentContext, method: str) -> None:
        ranks = context.tables["friedman_ranks.csv"]
        ranks = ranks[ranks[METHOD_COLUMN] == method].set_index(CONFIG_COLUMN)["rank_medio"].sort_values()
        test = context.tables["friedman.csv"].set_index(METHOD_COLUMN).loc[method]
        result = FriedmanResult(test["chi2"], test["p_valor"], ranks, test["cd"], int(test["n"]), int(test["k"]))
        figure = plot_critical_difference(
            result,
            equivalent_groups(ranks, result.critical_difference),
            f"Diagrama de diferença crítica (Nemenyi, {method})",
        )
        save_figure(figure, context.output / f"critical_difference_{method}.png")


class FailureExperiment(Experiment):
    name, title = "failures", "Análise global de falhas do pipeline"
    plot_files = ("failures.csv", "categories.csv", "feature_bins.csv")

    def __init__(self, data: IntegrationData, output: Path, pipeline_table: Path | None = None):
        super().__init__(data, output)
        self.pipeline_table = pipeline_table

    def metrics(self) -> pd.DataFrame:
        if self.pipeline_table is not None and self.pipeline_table.exists():
            return pd.read_csv(self.pipeline_table)
        return run_pipeline(self.data.final, workers=self.data.workers, progress=self.data.progress)

    def execute(self, context: ExperimentContext) -> ExperimentContext:
        features = compute_features(self.data.final, self.data.workers, self.data.progress)
        return context.with_tables({"failures.csv": failure_table(self.metrics(), features)})

    def aggregate(self, context: ExperimentContext) -> ExperimentContext:
        table = context.tables["failures.csv"]
        return context.with_tables(
            {
                "categories.csv": category_summary(table),
                "correlations.csv": feature_correlations(table),
                "feature_bins.csv": binned_summaries(table),
                "category_features.csv": category_by_feature(table),
            }
        )

    def save(self, context: ExperimentContext) -> None:
        save_tables(context)

    def plot(self, context: ExperimentContext) -> None:
        table = context.tables["failures.csv"]
        save_figure(plot_categories(context.tables["categories.csv"]), context.output / "categories.png")
        save_figure(plot_feature_bins(context.tables["feature_bins.csv"]), context.output / "feature_bins.png")
        worst = worst_cases(table, WORST_CASES)
        figure = plot_error_gallery(self.gallery(worst))
        save_figure(figure, context.output / "worst_cases.png")

    def gallery(self, worst: pd.DataFrame) -> list[tuple[str, object, object, object]]:
        pairs = self.data.final.set_index(PairColumn.ID)
        cases = []
        for _, row in worst.iterrows():
            image, reference = read_pair({PairColumn.ID: row[PairColumn.ID], **pairs.loc[row[PairColumn.ID]].to_dict()})
            predicted = restore_resolution(segment(image, reference).mask, image.shape)
            title = f"{row[PairColumn.ID]}\nDice {row['dice']:.3f} | {row[CATEGORY_COLUMN]}"
            cases.append((title, image, predicted, reference))
        return cases


class SensitivityExperiment(Experiment):
    name, title = "sensitivity", "Consolidação das análises de sensibilidade (Partes 1 a 3)"
    plot_files = ("sensitivity.csv",)

    def execute(self, context: ExperimentContext) -> ExperimentContext:
        return context.with_tables({"sensitivity.csv": consolidate(self.data)})

    def aggregate(self, context: ExperimentContext) -> ExperimentContext:
        return context.with_tables({"sensitivity_ranges.csv": sensitivity_ranges(context.tables["sensitivity.csv"])})

    def save(self, context: ExperimentContext) -> None:
        save_tables(context)

    def plot(self, context: ExperimentContext) -> None:
        figure = plot_sensitivity_panels(context.tables["sensitivity.csv"])
        save_figure(figure, context.output / "sensitivity_panels.png")


def package_versions() -> dict[str, str]:
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def environment_record(arguments: argparse.Namespace) -> dict:
    return {
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "pacotes": package_versions(),
        "semente": SEED,
        "argumentos": {key: str(value) for key, value in vars(arguments).items()},
    }


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parte 4: integração, avaliação e análise experimental")
    parser.add_argument("--data", type=Path, default=Path("dados"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--only", nargs="*", choices=["pipeline", "ablation", "failures", "sensitivity"])
    return parser.parse_args(argv)


def load_data(data_dir: Path, workers: int = 1, progress: Progress | None = None) -> IntegrationData:
    pairs = {subset: load_subset(data_dir, subset) for subset in (DEVELOPMENT_SUBSET, FINAL_SUBSET)}
    return IntegrationData(pairs, workers=workers, progress=progress)


def run_all(
    data: IntegrationData,
    output: Path = DEFAULT_OUTPUT,
    rerun: bool = False,
    only: Sequence[str] | None = None,
    sensitivity_root: Path = Path("."),
) -> dict[str, ExperimentContext]:
    chosen = set(only or ("pipeline", "ablation", "failures", "sensitivity"))
    results = {}
    if "pipeline" in chosen:
        results["pipeline"] = run_experiment(FinalPipelineExperiment, data, output / "pipeline", rerun)
    if "ablation" in chosen:
        results["ablation"] = run_experiment(AblationExperiment, data, output / "ablation", rerun)
    if "failures" in chosen:
        pipeline_table = output / "pipeline" / subset_file("pipeline", data.final_subset)
        experiment = FailureExperiment(data, output / "failures", pipeline_table)
        replot = not rerun and all((output / "failures" / file).exists() for file in FailureExperiment.plot_files)
        results["failures"] = experiment.run(replot=replot)
    if "sensitivity" in chosen:
        results["sensitivity"] = run_experiment(SensitivityExperiment, sensitivity_root, output / "sensitivity", rerun)
    return results


def main(argv: Sequence[str] | None = None) -> dict[str, ExperimentContext]:
    matplotlib.use("Agg")
    arguments = parse_arguments(argv)
    arguments.output.mkdir(parents=True, exist_ok=True)
    record = json.dumps(environment_record(arguments), indent=4, ensure_ascii=False)
    (arguments.output / "environment.json").write_text(record, encoding="utf-8")
    data = load_data(arguments.data, arguments.workers)
    return run_all(data, arguments.output, arguments.rerun, arguments.only)


if __name__ == "__main__":
    main()
