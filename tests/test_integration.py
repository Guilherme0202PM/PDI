"""Testes da Parte 4 (avaliação, pipeline, ablação, estatística, consolidação e falhas).

Uso:  python tests/test_integration.py   (também roda com pytest)
"""

import re
import tempfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ablation import (  # noqa: E402
    ALL_OFF_LABEL,
    ALL_ON_LABEL,
    Factor,
    Fixed,
    add_one_in,
    configuration_label,
    cumulative_path,
    explore,
    leave_one_out,
    main_effects,
)
from consolidation import consolidate, one_at_a_time  # noqa: E402
from dataset import Column  # noqa: E402
from evaluation import (  # noqa: E402
    ConfusionCounts,
    ErrorLabel,
    MaskEvaluation,
    SegmentationMetrics,
    dice_coefficient,
    error_map,
    hausdorff_95,
    image_diagonal,
    jaccard_index,
)
from failure_analysis import AREA_RATIO_COLUMN, Failure, best_by_condition, categorize, classify  # noqa: E402
from overview import (  # noqa: E402
    DECISIONS,
    ROOT,
    markdown_table,
    module_map,
    pipeline_overview,
    selected_configurations,
    unwrap,
)
from pipeline import (  # noqa: E402
    FINAL_PIPELINE,
    PipelineConfig,
    Resolution,
    SkipWhenEmpty,
    run_pipeline,
    trace_pipeline,
)
from plots import AQUA, ORANGE, error_overlay, hex_to_rgb  # noqa: E402
from postprocessing import FillHoles  # noqa: E402
from preprocessing import MASK_ON, Sample  # noqa: E402
from state_machine import State  # noqa: E402
from statistical_analysis import (  # noqa: E402
    bootstrap_ci,
    equivalent_groups,
    friedman_nemenyi,
    holm_correction,
    micro_average,
    nemenyi_critical_difference,
    paired_test,
    rank_biserial,
)

SIZE = 64
TOLERANCE = 1e-6


def square(top: int, left: int, side: int, size: int = SIZE) -> np.ndarray:
    mask = np.zeros((size, size), np.uint8)
    mask[top : top + side, left : left + side] = MASK_ON
    return mask


def lesion_image(size: int = 200, radius: int = 50) -> tuple[np.ndarray, np.ndarray]:
    image = np.full((size, size, 3), (170, 190, 220), np.uint8)
    reference = np.zeros((size, size), np.uint8)
    cv2.circle(image, (size // 2, size // 2), radius, (60, 40, 120), -1)
    cv2.circle(reference, (size // 2, size // 2), radius, MASK_ON, -1)
    return image, reference


def test_confusion_counts_match_a_hand_count():
    predicted, reference = square(0, 0, 4), square(2, 0, 4)
    counts = ConfusionCounts.from_masks(predicted, reference)
    assert (counts.tp, counts.fp, counts.fn) == (8, 8, 8)
    assert counts.tn == SIZE * SIZE - 24 and counts.total == SIZE * SIZE


def test_dice_and_jaccard_functions_follow_their_definitions():
    predicted, reference = square(0, 0, 4), square(2, 0, 4)
    assert abs(dice_coefficient(predicted, reference) - 0.5) < TOLERANCE
    assert abs(jaccard_index(predicted, reference) - 1 / 3) < TOLERANCE


def test_dice_is_a_monotone_function_of_jaccard():
    rng = np.random.default_rng(0)
    for _ in range(20):
        predicted = (rng.random((SIZE, SIZE)) > 0.5) * MASK_ON
        reference = (rng.random((SIZE, SIZE)) > 0.4) * MASK_ON
        jaccard = jaccard_index(predicted, reference)
        assert abs(dice_coefficient(predicted, reference) - 2 * jaccard / (1 + jaccard)) < TOLERANCE


def test_metrics_from_counts_equal_metrics_from_masks():
    predicted, reference = square(5, 5, 20), square(10, 8, 25)
    from_masks = SegmentationMetrics.from_masks(predicted, reference)
    from_counts = SegmentationMetrics.from_counts(ConfusionCounts.from_masks(predicted, reference))
    assert from_masks == from_counts


def test_counts_add_up_for_micro_averaging():
    a = ConfusionCounts(1, 2, 3, 4)
    b = ConfusionCounts(10, 20, 30, 40)
    assert a + b == ConfusionCounts(11, 22, 33, 44)


def test_rates_are_complements_of_sensitivity_and_specificity():
    counts = ConfusionCounts.from_masks(square(5, 5, 20), square(10, 8, 25))
    assert abs(counts.false_negative_rate + counts.sensitivity - 1) < 1e-6
    assert abs(counts.false_positive_rate + counts.specificity - 1) < 1e-6


def test_hd95_of_identical_masks_is_zero():
    mask = square(10, 10, 20)
    assert hausdorff_95(mask, mask) == 0.0


def test_hd95_of_a_shifted_square_is_the_shift():
    shift = 5
    distance = hausdorff_95(square(10, 10, 20), square(10, 10 + shift, 20))
    assert abs(distance - shift) < 0.5


def test_hd95_handles_empty_masks():
    empty, mask = np.zeros((SIZE, SIZE), np.uint8), square(10, 10, 20)
    assert hausdorff_95(empty, empty) == 0.0
    assert hausdorff_95(empty, mask) == image_diagonal(mask.shape)


def test_hd95_counts_the_image_border_as_boundary():
    full = np.full((SIZE, SIZE), MASK_ON, np.uint8)
    assert hausdorff_95(full, full) == 0.0


def test_error_map_labels_each_pixel_kind():
    labels = error_map(square(0, 0, 4), square(2, 0, 4))
    assert labels[0, 0] == ErrorLabel.FP and labels[2, 0] == ErrorLabel.TP
    assert labels[5, 0] == ErrorLabel.FN and labels[30, 30] == ErrorLabel.TN


def test_mask_evaluation_reports_counts_metrics_rates_and_distances():
    row = MaskEvaluation.from_masks(square(0, 0, 10), square(0, 0, 10)).as_dict()
    for column in ("vp", "fp", "fn", "vn", "dice", "jaccard", "precisao", "taxa_fp", "taxa_fn", "hd95", "hd95_rel"):
        assert column in row
    assert row["dice"] > 0.999 and row["hd95"] == 0.0


def test_error_overlay_colors_hits_and_extras():
    image = np.zeros((SIZE, SIZE, 3), np.uint8)
    overlay = error_overlay(image, square(0, 0, 4), square(2, 0, 4), alpha=1.0)
    assert np.allclose(overlay[2, 0], hex_to_rgb(AQUA)) and np.allclose(overlay[0, 0], hex_to_rgb(ORANGE))
    assert (overlay[40, 40] == 0).all()


def test_bootstrap_ci_is_reproducible_and_contains_the_mean():
    values = np.random.default_rng(1).normal(0.8, 0.1, 100)
    low, high = bootstrap_ci(values)
    assert (low, high) == bootstrap_ci(values)
    assert low < values.mean() < high


def test_paired_test_detects_a_consistent_improvement():
    before = np.linspace(0.5, 0.8, 30)
    result = paired_test(before + 0.05, before)
    assert result.improved == 30 and result.worsened == 0
    assert result.p_value < 0.001 and abs(result.rank_biserial - 1) < TOLERANCE
    assert abs(result.mean_difference - 0.05) < TOLERANCE


def test_paired_test_without_differences_is_not_significant():
    values = np.linspace(0, 1, 10)
    assert paired_test(values, values).p_value == 1.0


def test_rank_biserial_sign_follows_the_direction():
    assert rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert rank_biserial(np.array([-1.0, -2.0])) == -1.0


def test_holm_correction_matches_the_textbook_example():
    adjusted = holm_correction([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06, 0.02])


def test_nemenyi_critical_difference_matches_demsar_table():
    assert abs(nemenyi_critical_difference(4, 10) - 2.569 * np.sqrt(4 * 5 / 60)) < 0.01


def test_friedman_ranks_the_best_configuration_first():
    rng = np.random.default_rng(2)
    rows = [
        {"id": i, "config": name, "dice": base + rng.normal(0, 0.01)}
        for i in range(30)
        for name, base in (("boa", 0.9), ("media", 0.7), ("ruim", 0.5))
    ]
    result = friedman_nemenyi(pd.DataFrame(rows), "config", "dice")
    assert list(result.average_ranks.index) == ["boa", "media", "ruim"]
    assert result.p_value < 0.001 and result.n_images == 30 and result.n_configurations == 3


def test_equivalent_groups_join_configurations_closer_than_the_cd():
    ranks = pd.Series({"a": 1.0, "b": 1.3, "c": 3.0})
    assert equivalent_groups(ranks, 0.5) == [("a", "b")]


def test_micro_average_weights_pixels_or_images():
    table = pd.DataFrame([{"vp": 90, "fp": 10, "fn": 0, "vn": 900}, {"vp": 0, "fp": 1, "fn": 1, "vn": 8}])
    raw, weighted = micro_average(table), micro_average(table, normalized=True)
    assert raw["dice"] > 0.9
    assert weighted["dice"] < raw["dice"]


class AddOne(State[Sample]):
    def execute(self, sample: Sample) -> Sample:
        return Sample(mask=sample.mask + 1)


def test_explore_visits_every_combination_once():
    plan = [Fixed(AddOne()), Factor("a", "A", "A", AddOne()), Factor("b", "B", "B", AddOne())]
    leaves = explore(plan, Sample(mask=np.zeros(1, int)))
    assert len(leaves) == 4
    totals = {(levels["a"], levels["b"]): int(sample.mask[0]) for levels, sample in leaves}
    assert totals == {(False, False): 1, (False, True): 2, (True, False): 2, (True, True): 3}


def test_configuration_label_names_the_extremes():
    factors = [Factor("a", "A", "A", AddOne()), Factor("b", "B", "B", AddOne())]
    assert configuration_label({"a": False, "b": False}, factors) == ALL_OFF_LABEL
    assert configuration_label({"a": True, "b": True}, factors) == ALL_ON_LABEL
    assert configuration_label({"a": True, "b": False}, factors) == "A"


def synthetic_ablation() -> tuple[pd.DataFrame, list[Factor]]:
    factors = [Factor("a", "A", "A", AddOne()), Factor("b", "B", "B", AddOne())]
    rows = [
        {Column.ID: f"img{i}", "a": a, "b": b, "dice": 0.5 + 0.2 * a - 0.05 * b + 0.001 * i}
        for i in range(12)
        for a in (False, True)
        for b in (False, True)
    ]
    return pd.DataFrame(rows), factors


def test_leave_one_out_add_one_in_and_main_effects_recover_the_simulated_effects():
    table, factors = synthetic_ablation()
    for analysis in (leave_one_out, add_one_in, main_effects):
        result = analysis(table, factors).set_index("etapa")["delta_medio"]
        assert abs(result["A"] - 0.2) < TOLERANCE and abs(result["B"] + 0.05) < TOLERANCE


def test_cumulative_path_adds_up_to_the_full_configuration():
    table, factors = synthetic_ablation()
    path = cumulative_path(table, factors)
    assert list(path["etapa"]) == [ALL_OFF_LABEL, "A", "B"]
    assert abs(path["media"].iloc[0] + path["delta"].iloc[1:].sum() - path["media"].iloc[-1]) < TOLERANCE


def test_skip_when_empty_leaves_empty_masks_untouched():
    empty = Sample(mask=np.zeros((5, 5), np.uint8))
    state = SkipWhenEmpty(FillHoles())
    assert state.execute(empty) is empty and state.name == FillHoles().name


def test_pipeline_states_follow_the_three_parts_in_order():
    names = [state.name for state in FINAL_PIPELINE.states()]
    assert names[0].startswith("Padronizar") and names[1] == "Remover pelos"
    assert names.index("Otsu") < names.index("Preencher buracos") < len(names) - 1
    assert [s.name for s in PipelineConfig(preprocessing=None).states()][1] == "Sem tratamento"


def test_run_pipeline_segments_a_synthetic_lesion_at_both_resolutions():
    image, reference = lesion_image()
    with tempfile.TemporaryDirectory() as folder:
        cv2.imwrite(str(Path(folder) / "ISIC_1.jpg"), image)
        cv2.imwrite(str(Path(folder) / "ISIC_1_segmentation.png"), reference)
        pairs = pd.DataFrame(
            [
                {
                    Column.ID: "ISIC_1",
                    Column.IMAGE: f"{folder}/ISIC_1.jpg",
                    Column.MASK: f"{folder}/ISIC_1_segmentation.png",
                }
            ]
        )
        original = run_pipeline(pairs, masks_dir=Path(folder) / "masks")
        standardized = run_pipeline(pairs, resolution=Resolution.STANDARDIZED)
        assert (Path(folder) / "masks" / "ISIC_1_segmentation.png").exists()
    assert original.loc[0, "dice"] > 0.9 and standardized.loc[0, "dice"] > 0.9
    assert original.loc[0, "vp"] + original.loc[0, "fn"] == np.count_nonzero(reference)


def test_trace_pipeline_records_every_step_and_scores_masks():
    frames = trace_pipeline(*lesion_image())
    assert len(frames) == len(FINAL_PIPELINE.states()) + 1
    assert frames[0].evaluation is None and frames[-1].evaluation.metrics.dice > 0.9


def failure_row(**values) -> pd.Series:
    base = {"jaccard": 0.3, "dice": 0.46, "vp": 10, "fp": 5, "fn": 5, AREA_RATIO_COLUMN: 1.0}
    return pd.Series({**base, **values})


def test_failures_are_classified_by_their_dominant_error():
    assert classify(failure_row(jaccard=0.8)) is Failure.SUCCESS
    assert classify(failure_row(vp=0, fp=0)) is Failure.EMPTY
    assert classify(failure_row(dice=0.05)) is Failure.WRONG_REGION
    assert classify(failure_row(**{AREA_RATIO_COLUMN: 3.0})) is Failure.OVER
    assert classify(failure_row(**{AREA_RATIO_COLUMN: 0.3})) is Failure.UNDER
    assert classify(failure_row()) is Failure.BOUNDARY


def test_categorize_adds_the_area_ratio_and_category():
    table = pd.DataFrame([{"jaccard": 0.2, "dice": 0.33, "vp": 10, "fp": 40, "fn": 0, "hd95_rel": 0.1}])
    result = categorize(table)
    assert result.loc[0, AREA_RATIO_COLUMN] == 5.0 and result.loc[0, "categoria"] == Failure.OVER.value


def test_one_at_a_time_keeps_the_other_parameters_at_the_base():
    table = pd.DataFrame({"a": ["1", "2", "1", "2"], "b": ["x", "x", "y", "y"]})
    assert list(one_at_a_time(table, {"a": "1", "b": "x"}, "a").index) == [0, 1]


def test_consolidate_reads_the_three_committed_result_folders():
    table = consolidate(ROOT)
    assert set(table["parte"]) == {"1", "2", "3"}
    assert table["selecionado"].any() and table["media"].notna().all()


def test_best_by_condition_picks_the_top_image_of_each_condition_without_repeats():
    rng = np.random.default_rng(3)
    table = pd.DataFrame(
        {
            Column.ID: [f"img{i}" for i in range(40)],
            "dice": rng.random(40),
            "fracao_lesao": rng.random(40),
            "fracao_pelos": rng.random(40),
            "contraste_lab": rng.random(40) * 100,
            "toca_borda": rng.random(40) > 0.5,
            "fracao_vinheta": rng.random(40) * 0.4,
        }
    )
    best = best_by_condition(table)
    assert best[Column.ID].is_unique and len(best) == 6
    small = table[table["fracao_lesao"] <= table["fracao_lesao"].quantile(0.25)]
    assert best.iloc[0][Column.ID] == small.loc[small["dice"].idxmax(), Column.ID]


def test_overview_has_one_documented_row_per_pipeline_step():
    table = pipeline_overview()
    assert len(table) == len(FINAL_PIPELINE.states())
    assert all(type(unwrap(state)) in DECISIONS for state in FINAL_PIPELINE.states())
    assert "threshold=40" in table.loc[table["etapa"] == "Remover pelos", "parâmetros"].item()


def test_overview_links_point_to_the_definition_line():
    links = [*pipeline_overview()["código"], *selected_configurations()["constante"]]
    for text in links:
        name, path, line = re.fullmatch(r"\[(\w+)\]\(([\w./]+)#L(\d+)\)", text).groups()
        source = (ROOT / path).read_text().splitlines()[int(line) - 1 :]
        assert any(re.match(rf"(class {name}\b|{name}\s*[:=])", row) for row in source[:3]), text


def test_overview_evidence_links_reach_existing_sections():
    for decision in DECISIONS.values():
        path, anchor = decision.evidence.split("#")
        headings = re.findall(r"^#+ (.*)$", (ROOT / path).read_text(), re.MULTILINE)
        slugs = {re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-") for heading in headings}
        assert anchor in slugs, decision.evidence


def test_module_map_links_reach_the_files():
    for text in module_map()["módulo"]:
        name, path = re.fullmatch(r"\[([\w.]+)\]\(([\w./]+)\)", text).groups()
        assert (ROOT / path).is_file() and Path(path).name == name, text


def test_markdown_table_escapes_pipes():
    table = markdown_table(pd.DataFrame({"a": ["x|y"]}))
    assert table.splitlines()[-1] == "| x\\|y |"


if __name__ == "__main__":
    tests = {name: function for name, function in sorted(globals().items()) if name.startswith("test_")}
    for name, function in tests.items():
        function()
        print("ok ", name)
    print(f"\n{len(tests)} testes passaram")
