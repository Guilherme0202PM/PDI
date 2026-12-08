"""Testes dos módulos reaproveitáveis (motor de estados, avaliação, pré-processamento, segmentação, dataset
e pós-processamento).  Uso:  python tests/test_modules.py   (também roda com pytest)

Os testes da Parte 3 usam formas sintéticas; os da Parte 2 conferem a configuração final versionada.
"""

import json
import tempfile
import zipfile
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path
from typing import ClassVar

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dataset import (
    Column,
    DriveSource,
    LocalSource,
    PreprocessedCache,
    Subset,
    Version,
    _list_drive_files,
    inspect_pairs,
    isic_subsets,
    load_pairs,
    load_valid_pairs,
    prepare_enabled,
    validate_pairs,
)
from evaluation import (
    BASIC_METRICS,
    JACCARD_THRESHOLD,
    METRIC_COLUMNS,
    Color,
    SegmentationMetrics,
    overlay_contours,
)
from experiment import (
    Candidate,
    Experiment,
    SampleSet,
    can_replot,
    evaluate_candidates,
    run_experiment,
    save_figure,
)
from postprocessing import (
    SELECTED_CONFIG,
    CentralCriterion,
    Closing,
    Components,
    DouglasPeucker,
    FillHoles,
    FourierDescriptors,
    Gaussian,
    LargestCriterion,
    Opening,
    RasterMedian,
    SelectRegion,
    compute_measures,
    full_workflow,
    refinement,
)
from preprocessing import (
    INITIAL_PREPROCESSING,
    MASK_ON,
    SELECTED_PREPROCESSING,
    ElementShape,
    InpaintMethod,
    PreprocessingConfig,
    RemoveHair,
    Sample,
    Standardize,
    extract_contour,
    hair_removal_machine,
    preprocess,
    standardize_image,
)
from segmentation import (
    CANDIDATE_CHANNELS,
    CHANNEL_POLARITY,
    FINAL_CONFIGURATION,
    SELECTED_REGION_GROWING,
    SELECTED_SEGMENTATION,
    Channel,
    ExcludeVignette,
    ExtractChannel,
    FinalConfiguration,
    GrowRegion,
    Method,
    OtsuThreshold,
    Polarity,
    SegmentationConfig,
    SmoothChannel,
    Smoothing,
    SmoothingKind,
    config_grid,
    extract_channel,
    extract_channels,
    vignette_mask,
)
from state_machine import InvalidMachine, NoTransition, State, StateMachine, StepLimitExceeded, UnknownState

SKIN_BGR, LESION_BGR = (150, 170, 220), (40, 60, 110)
DESCRIBE_COLUMNS = ("metodo", "filtro", "param", "vinheta", "tolerancia")


# ============================================================================
# Motor de máquina de estados
# ============================================================================
LOW_LIMIT = 5


@dataclass(frozen=True)
class Add(State[int]):
    value: int

    @property
    def name(self) -> str:
        return f"Add({self.value})"

    def execute(self, context: int) -> int:
        return context + self.value


class Double(State[int]):
    def execute(self, context: int) -> int:
        return context * 2


def raises(exception, function) -> bool:
    try:
        function()
    except exception:
        return True
    return False


def branching() -> StateMachine[int]:
    """inicio --(par)--> metade | --(sempre)--> dobro; os dois terminam em fim."""
    m = StateMachine("Branching")
    start = m.add_state(Add(0), "start", initial=True)
    half = m.add_state(Add(-1), "minus_one")
    double = m.add_state(Double(), "double")
    end = m.add_state(Add(100), "end", final=True)
    m.add_transition(start, half, lambda c: c % 2 == 0, label="even")
    m.add_transition(start, double)
    m.add_transition(half, end).add_transition(double, end)
    return m


def test_linear_runs_in_list_order():
    assert StateMachine.linear([Add(1), Double()]).execute(3) == 8  # (3+1)*2
    assert StateMachine.linear([Double(), Add(1)]).execute(3) == 7  # 3*2+1


def test_steps_returns_the_state_trail():
    steps = list(StateMachine.linear([Add(1), Double(), Add(10)]).steps(0))
    assert [p.name for p in steps] == ["Add(1)", "Double", "Add(10)"]
    assert [p.context for p in steps] == [1, 2, 12]
    assert steps[-1].transition is None and steps[0].transition.target == "Double"


def test_execute_and_steps_give_the_same_result():
    m = StateMachine.linear([Add(2), Double(), Add(3)])
    assert m.execute(5) == list(m.steps(5))[-1].context


def test_repeated_names_get_a_suffix():
    names = [p.name for p in StateMachine.linear([Double(), Double(), Double()]).steps(1)]
    assert names == ["Double", "Double#2", "Double#3"]


def test_guard_chooses_the_branch():
    m = branching()
    assert m.execute(4) == 4 - 1 + 100  # par: passa por menos_um
    assert m.execute(3) == 3 * 2 + 100  # ímpar: cai na transição sem guarda


def test_first_true_guard_wins():
    m = StateMachine()
    a = m.add_state(Add(0), "a", initial=True)
    x = m.add_state(Add(1), "x", final=True)
    y = m.add_state(Add(2), "y", final=True)
    m.add_transition(a, x, lambda c: True).add_transition(a, y, lambda c: True)
    assert m.execute(0) == 1


def test_start_can_be_chosen():
    m = StateMachine.linear([Add(1), Double(), Add(10)])
    assert m.execute(5, start="Double") == 20


def test_final_state_stops_even_with_outgoing_transition():
    m = StateMachine()
    a = m.add_state(Add(1), "a", initial=True, final=True)
    b = m.add_state(Add(100), "b", final=True)
    m.add_transition(a, b)
    assert m.execute(0) == 1


def test_machine_is_a_state_and_can_be_nested():
    inner = StateMachine.linear([Add(1), Double()], name="Inner")
    outer = StateMachine.linear([Add(10), inner, Add(1)], name="Outer")
    assert outer.execute(0) == (10 + 1) * 2 + 1
    assert [p.name for p in outer.steps(0)] == ["Add(10)", "Inner", "Add(1)"]


def test_original_context_is_not_modified():
    input_value = 7
    StateMachine.linear([Add(1), Double()]).execute(input_value)
    assert input_value == 7


def test_observers_see_entry_and_exit():
    events = []
    m = StateMachine.linear([Add(1), Double()])
    m.on_enter(lambda name, c: events.append(("entra", name, c)))
    m.on_exit(lambda name, c: events.append(("sai", name, c)))
    m.execute(3)
    assert events == [("entra", "Add(1)", 3), ("sai", "Add(1)", 4), ("entra", "Double", 4), ("sai", "Double", 8)]


def test_no_valid_transition_raises():
    m = StateMachine()
    a = m.add_state(Add(0), "a", initial=True)
    b = m.add_state(Add(0), "b", final=True)
    m.add_transition(a, b, lambda c: False)
    assert raises(NoTransition, lambda: m.execute(0))


def test_infinite_loop_is_interrupted():
    m = StateMachine(max_steps=LOW_LIMIT)
    a = m.add_state(Add(1), "a", initial=True)
    m.add_state(Add(0), "end", final=True)
    m.add_transition(a, a)
    assert raises(StepLimitExceeded, lambda: m.execute(0))


def test_unknown_state_and_duplicate_name():
    m = StateMachine.linear([Add(1)])
    assert raises(UnknownState, lambda: m.add_transition("Add(1)", "does_not_exist"))
    assert raises(UnknownState, lambda: m.execute(0, start="does_not_exist"))
    assert raises(InvalidMachine, lambda: m.add_state(Add(1)))
    assert raises(InvalidMachine, lambda: StateMachine.linear([]))


def test_validate_accepts_correct_machines():
    assert branching().validate() is not None
    assert StateMachine.linear([Add(1), Double()]).validate() is not None


def test_validate_reports_each_kind_of_problem():
    unmarked = StateMachine()
    unmarked.add_state(Add(0), "a")
    assert raises(InvalidMachine, unmarked.validate)

    stray = StateMachine()
    stray.add_state(Add(0), "a", initial=True, final=True)
    stray.add_state(Add(0), "orphan")
    assert raises(InvalidMachine, stray.validate)  # estado inalcançável

    dead_end = StateMachine()
    a = dead_end.add_state(Add(0), "a", initial=True)
    b = dead_end.add_state(Add(0), "b")
    dead_end.add_state(Add(0), "end", final=True)
    dead_end.add_transition(a, b)
    assert raises(InvalidMachine, dead_end.validate)  # b não é final e não tem saída

    shadowed = StateMachine()
    a = shadowed.add_state(Add(0), "a", initial=True)
    x = shadowed.add_state(Add(0), "x", final=True)
    y = shadowed.add_state(Add(0), "y", final=True)
    shadowed.add_transition(a, x).add_transition(a, y, lambda c: True)
    assert raises(InvalidMachine, shadowed.validate)  # a transição para y nunca dispara


def test_mermaid_describes_states_and_guards():
    text = branching().to_mermaid()
    assert text.startswith("stateDiagram-v2")
    assert 'state "start" as e0' in text and "[*] --> e0" in text
    assert "e0 --> e1 : even" in text and "e3 --> [*]" in text


# ============================================================================
# Pós-processamento (formas sintéticas)
# ============================================================================
SIDE = 600
SHAPE = (SIDE, SIDE)
CENTER = (SIDE // 2, SIDE // 2)
RADIUS = 150
STAR_LOBES, STAR_AMPLITUDE, STAR_POINTS = 10, 0.15, 2000
ELLIPSE_ANGLES = (0, 30, 77, 120)
SYMMETRY_TOLERANCE = 0.02
AREA_TOLERANCE = 0.02
BRIDGE_KERNEL = 7


def make_ellipse(a, b, angle=0, center=CENTER):
    mask = np.zeros(SHAPE, np.uint8)
    cv2.ellipse(mask, center, (a, b), angle, 0, 360, MASK_ON, -1)
    return mask


def make_star(lobes=STAR_LOBES, amplitude=STAR_AMPLITUDE, radius=RADIUS):
    t = np.linspace(0, 2 * np.pi, STAR_POINTS, endpoint=False)
    r = radius * (1 + amplitude * np.sin(lobes * t))
    mask = np.zeros(SHAPE, np.uint8)
    points = np.stack([CENTER[0] + r * np.cos(t), CENTER[1] + r * np.sin(t)], axis=1).astype(np.int32)
    cv2.fillPoly(mask, [points], MASK_ON)
    return mask


def two_squares_with_bridge():
    """Quadrados ligados por uma ponte de 3 px: abertura e fechamento dão resultados diferentes."""
    mask = np.zeros((80, 80), np.uint8)
    mask[10:30, 10:30] = MASK_ON
    mask[10:30, 36:56] = MASK_ON
    mask[18:21, 30:36] = MASK_ON
    return mask


def measures(mask):
    return compute_measures(Sample(mask=mask))


# ------------------------------------------------------------------ medidas
def test_circle_is_symmetric_and_smooth():
    m = measures(make_ellipse(RADIUS, RADIUS))
    assert m.asymmetry.mean < 0.01 and m.asymmetry.rotation_180 < 0.01
    assert m.irregularity.solidity > 0.99 and m.irregularity.hf_energy < 1e-3


def test_asymmetry_is_rotation_invariant():
    # elipse é simétrica nos dois eixos principais, qualquer que seja o ângulo
    for angle in ELLIPSE_ANGLES:
        assert measures(make_ellipse(200, 80, angle)).asymmetry.mean < SYMMETRY_TOLERANCE


def test_droplet_is_only_asymmetric_on_minor_axis():
    droplet = make_ellipse(120, 120) | make_ellipse(60, 60, center=(420, 300))
    a = measures(droplet).asymmetry
    assert a.major_axis < 0.01 and a.minor_axis > 0.1


def test_star_is_more_irregular_than_circle():
    circle, star = measures(make_ellipse(RADIUS, RADIUS)).irregularity, measures(make_star()).irregularity
    assert star.compactness > circle.compactness and star.solidity < circle.solidity
    assert star.hf_energy > 10 * circle.hf_energy


# ------------------------------------------------------------------ suavização
def test_smoothing_reduces_irregularity_and_keeps_area():
    sample = Sample(mask=make_star())
    before = compute_measures(sample).irregularity
    for smoother in (Gaussian(8), FourierDescriptors(6)):
        after = compute_measures(smoother.execute(sample)).irregularity
        assert after.hf_energy < before.hf_energy
        assert abs(after.area / before.area - 1) < AREA_TOLERANCE


def test_all_smoothers_keep_image_shape():
    sample = Sample(mask=make_star())
    for smoother in (Gaussian(4), FourierDescriptors(8), DouglasPeucker(5), RasterMedian(15)):
        smoothed = smoother.execute(sample)
        assert smoothed.mask.shape == sample.mask.shape
        assert abs(np.count_nonzero(smoothed.mask) / np.count_nonzero(sample.mask) - 1) < 0.05
        assert smoother.name and smoother.technique


def test_sample_is_immutable_and_smoothing_does_not_modify_original():
    sample = Sample(mask=make_star())
    snapshot = sample.mask.copy()
    Gaussian(8).execute(sample)
    assert np.array_equal(sample.mask, snapshot) and sample.provided_contour is None


# ------------------------------------------------------------------ refinamento
def test_holes_and_islands():
    mask = make_ellipse(RADIUS, RADIUS)
    expected = np.count_nonzero(mask)
    mask[280:320, 280:320] = 0  # buraco
    mask[10:30, 10:30] = MASK_ON  # ilha
    result = refinement([FillHoles(), SelectRegion(LargestCriterion())]).execute(Sample(mask=mask)).mask
    assert result[CENTER[1], CENTER[0]] == MASK_ON and result[20, 20] == 0
    assert np.count_nonzero(result) == expected


def test_central_criterion_prefers_the_center_component():
    mask = np.zeros(SHAPE, np.uint8)
    cv2.circle(mask, CENTER, 40, MASK_ON, -1)  # pequeno, no centro
    cv2.circle(mask, (80, 80), 70, MASK_ON, -1)  # maior, no canto
    largest = SelectRegion(LargestCriterion()).transform(mask)
    central = SelectRegion(CentralCriterion()).transform(mask)
    assert largest[80, 80] == MASK_ON and central[CENTER[1], CENTER[0]] == MASK_ON


def test_avoid_border_prefers_component_not_touching_border():
    mask = np.zeros(SHAPE, np.uint8)
    mask[:, :200] = MASK_ON  # grande, encostado na borda
    cv2.circle(mask, (400, 300), 40, MASK_ON, -1)  # menor, livre
    default = SelectRegion(CentralCriterion(min_fraction=0.0)).transform(mask)
    avoiding = SelectRegion(CentralCriterion(min_fraction=0.0, avoid_border=True)).transform(mask)
    assert default[300, 100] == 0 and avoiding[300, 400] == MASK_ON


def test_components_counts_regions_and_borders():
    mask = np.zeros((50, 50), np.uint8)
    mask[0:10, 0:10] = MASK_ON
    mask[20:30, 20:30] = MASK_ON
    components = Components.from_mask(mask)
    assert components.count == 2 and components.touch_border().sum() == 1


def test_list_order_changes_the_result():
    sample = Sample(mask=two_squares_with_bridge())
    open_then_close = refinement([Opening(BRIDGE_KERNEL), Closing(BRIDGE_KERNEL)]).execute(sample).mask
    close_then_open = refinement([Closing(BRIDGE_KERNEL), Opening(BRIDGE_KERNEL)]).execute(sample).mask
    assert not np.array_equal(open_then_close, close_then_open)


def test_empty_refinement_does_not_change_mask():
    mask = make_star()
    assert np.array_equal(refinement([]).execute(Sample(mask=mask)).mask, mask)


def test_element_shape_uses_opencv_flags():
    assert (ElementShape.RECTANGLE.value, ElementShape.ELLIPSE.value, ElementShape.CROSS.value) == (
        cv2.MORPH_RECT,
        cv2.MORPH_ELLIPSE,
        cv2.MORPH_CROSS,
    )


# ------------------------------------------------------------------ máquina de estados
def test_refinement_steps_follow_list_order_and_end_at_execute_result():
    machine = SELECTED_CONFIG.refinement()
    sample = Sample(mask=make_star())
    steps = list(machine.steps(sample))
    assert [type(p.state) for p in steps] == [type(e) for e in SELECTED_CONFIG.refinement_stages]
    assert np.array_equal(steps[-1].context.mask, machine.execute(sample).mask)


def test_full_workflow_refines_smooths_and_measures():
    workflow = SELECTED_CONFIG.workflow().validate()
    sample = Sample(mask=make_star(), reference=make_ellipse(RADIUS, RADIUS))
    steps = list(workflow.steps(sample))
    assert [p.name for p in steps] == ["Refinamento", SELECTED_CONFIG.smoother.name, "Medir"]
    assert steps[-1].context.measures is not None and steps[0].context.measures is None
    assert 0 < steps[-1].context.metrics().dice <= 1


# ------------------------------------------------------------------ métricas
# ============================================================================
# Avaliação
# ============================================================================
def test_metrics_for_identical_and_disjoint_masks():
    a = make_ellipse(100, 100)
    disjoint = make_ellipse(100, 100, center=(CENTER[0] + 250, CENTER[1]))  # dentro da imagem, sem tocar em `a`
    assert not (a & disjoint).any()
    same = SegmentationMetrics.from_masks(a, a)
    assert all(abs(getattr(same, name) - 1) < 1e-6 for name in SegmentationMetrics.names())
    other = SegmentationMetrics.from_masks(a, disjoint)
    assert other.dice < 1e-6 and other.jaccard_threshold == 0 and other.sensitivity < 1e-6


def test_jaccard_threshold_zeroes_scores_below_the_official_limit():
    reference = np.zeros(SHAPE, np.uint8)
    reference[:, :100] = MASK_ON
    half, most = np.zeros_like(reference), np.zeros_like(reference)
    half[:, 50:150] = MASK_ON  # Jaccard 1/3
    most[:, 10:100] = MASK_ON  # Jaccard 0.9
    assert SegmentationMetrics.from_masks(half, reference).jaccard_threshold == 0
    scored = SegmentationMetrics.from_masks(most, reference)
    assert abs(scored.jaccard_threshold - scored.jaccard) < 1e-12 and scored.jaccard > JACCARD_THRESHOLD


def test_metrics_as_dict_uses_result_columns_and_respects_the_selection():
    metrics = SegmentationMetrics.from_masks(make_star(), make_ellipse(RADIUS, RADIUS))
    assert list(metrics.as_dict()) == [
        "dice",
        "jaccard",
        "jaccard_limiar",
        "sensibilidade",
        "especificidade",
        "acuracia",
    ]
    assert list(metrics.as_dict(BASIC_METRICS)) == ["dice", "jaccard", "sensibilidade", "especificidade"]


def test_overlay_contours_draws_each_layer_in_its_color_as_rgb():
    image = np.zeros((100, 100, 3), np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    cv2.circle(mask, (50, 50), 20, MASK_ON, -1)
    overlay = overlay_contours(image, [(mask, Color.RED)], thickness=1)
    assert overlay.shape == image.shape and tuple(overlay[50, 30]) == Color.RED  # borda do círculo
    assert not overlay[50, 50].any() and not image.any()  # centro e entrada intactos


# ============================================================================
# Pré-processamento
# ============================================================================
def synthetic_image(size=200, lesion_radius=50):
    """Pele clara com uma lesão escura e mais saturada no centro, e a referência correspondente."""
    image = np.full((size, size, 3), SKIN_BGR, np.uint8)
    reference = np.zeros((size, size), np.uint8)
    cv2.circle(image, (size // 2, size // 2), lesion_radius, LESION_BGR, -1)
    cv2.circle(reference, (size // 2, size // 2), lesion_radius, MASK_ON, -1)
    return image, reference


def test_standardize_keeps_the_aspect_ratio_and_limits_the_largest_side():
    sample = Sample(image=np.zeros((300, 600, 3), np.uint8))
    assert Standardize(100).execute(sample).image.shape == (50, 100, 3)


def test_standardize_keeps_the_reference_binary():
    reference = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    result = Standardize(100).execute(Sample(image=np.zeros((256, 256, 3), np.uint8), reference=reference))
    assert set(np.unique(result.reference)) <= {0, MASK_ON} and result.reference.shape == (100, 100)


def test_remove_hair_detects_and_inpaints_a_thin_dark_line():
    image = np.full((100, 100, 3), SKIN_BGR, np.uint8)
    cv2.line(image, (10, 50), (90, 50), (20, 20, 20), 2)
    result = RemoveHair().execute(Sample(image=image))
    assert result.hair_mask[50, 50] == MASK_ON and result.hair_mask[10, 10] == 0
    assert np.abs(result.image[50, 50].astype(int) - np.array(SKIN_BGR)).max() < 10
    assert np.array_equal(result.image_with_hair, image)


def test_sample_is_immutable_and_with_mask_resets_derived_fields():
    sample = Sample(mask=make_star(), provided_contour=np.zeros((4, 2)), measures=object())
    other = sample.with_mask(make_ellipse(50, 50))
    assert other.provided_contour is None and other.measures is None and sample.measures is not None
    try:
        sample.mask = None
    except FrozenInstanceError:
        return
    raise AssertionError("Sample deveria ser imutável")


def test_extract_contour_of_empty_and_filled_masks():
    assert extract_contour(np.zeros(SHAPE, np.uint8)) is None
    contour = extract_contour(make_ellipse(RADIUS, RADIUS))
    assert contour.ndim == 2 and contour.shape[1] == 2 and abs(contour[:, 0].mean() - CENTER[0]) < 1


def test_selected_preprocessing_matches_part_1():
    config = SELECTED_PREPROCESSING
    assert (config.size, config.kernel_size, config.threshold, config.radius) == (1024, 9, 40, 1)
    assert config.element_shape is ElementShape.RECTANGLE and config.method is InpaintMethod.NAVIER_STOKES


def test_preprocess_reads_files_and_runs_the_machine():
    image, reference = synthetic_image()
    with tempfile.TemporaryDirectory() as folder:
        image_path, reference_path = Path(folder) / "ISIC_0000001.jpg", Path(folder) / "ISIC_0000001_segmentation.png"
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(reference_path), reference)
        sample = preprocess(image_path, reference_path)
    assert max(sample.image.shape[:2]) == SELECTED_PREPROCESSING.size
    assert sample.reference.shape == sample.image.shape[:2] and sample.hair_mask is not None


# ============================================================================
# Segmentação
# ============================================================================
def test_extract_channel_matches_extract_channels_for_every_channel():
    image = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    channels = extract_channels(image)
    assert set(channels) == set(Channel)
    assert all(np.array_equal(extract_channel(image, channel), channels[channel]) for channel in Channel)


def test_otsu_separates_a_synthetic_lesion():
    image, reference = synthetic_image()
    config = SegmentationConfig.otsu(Channel.S, Smoothing(SmoothingKind.GAUSSIAN, 2))
    result = config.machine().execute(Sample(image=image, reference=reference))
    assert SegmentationMetrics.from_masks(result.mask, reference).dice > 0.95
    assert isinstance(result.threshold, int) and 0 < result.threshold < 255


def test_region_growing_recovers_the_lesion_from_the_center_seed():
    image, reference = synthetic_image()
    result = (
        SegmentationConfig.region_growing(Channel.B, tolerance=30)
        .machine()
        .execute(Sample(image=image, reference=reference))
    )
    assert result.seed == (100, 100) and result.seed_value == LESION_BGR[0]
    assert SegmentationMetrics.from_masks(result.mask, reference).dice > 0.99


def test_region_growing_area_grows_with_the_tolerance():
    image, _ = synthetic_image()
    areas = [
        np.count_nonzero(SegmentationConfig.region_growing(Channel.B, tol).machine().execute(Sample(image=image)).mask)
        for tol in (10, 60, 200)
    ]
    assert areas[0] <= areas[1] <= areas[2] and areas[2] > areas[0]


def test_vignette_mask_flags_only_dark_regions_connected_to_the_border():
    image, _ = synthetic_image()
    image[:30, :30] = 0  # canto escuro
    cv2.circle(image, (100, 100), 5, (0, 0, 0), -1)  # mancha escura interna: não é vinheta
    vignette = vignette_mask(image)
    assert vignette[5, 5] == MASK_ON and vignette[100, 100] == 0
    valid = ExcludeVignette().execute(ExtractChannel(Channel.S).execute(Sample(image=image))).valid
    assert not valid[5, 5] and valid[100, 100]


def test_exclude_vignette_is_ignored_when_almost_the_whole_image_is_dark():
    sample = ExtractChannel(Channel.S).execute(Sample(image=np.zeros((50, 50, 3), np.uint8)))
    assert ExcludeVignette().execute(sample).valid.all()


def test_smoothing_applies_gaussian_and_median():
    noisy = np.full((60, 60), 100, np.uint8)
    noisy[30, 30] = 255
    assert Smoothing(SmoothingKind.MEDIAN, 5).apply(noisy)[30, 30] == 100
    assert Smoothing(SmoothingKind.GAUSSIAN, 3).apply(noisy).max() < 255


def test_config_builds_the_expected_states_in_order():
    otsu = SegmentationConfig.otsu(Channel.S, Smoothing(SmoothingKind.GAUSSIAN, 8), remove_vignette=True)
    assert [type(s) for s in otsu.states()] == [ExtractChannel, SmoothChannel, ExcludeVignette, OtsuThreshold]
    growing = SegmentationConfig.region_growing(Channel.B, 48)
    assert [type(s) for s in growing.states()] == [ExtractChannel, GrowRegion]
    assert otsu.machine().validate() is not None and CHANNEL_POLARITY[Channel.S] is Polarity.LIGHT


def test_config_describe_uses_the_result_columns():
    otsu = SegmentationConfig.otsu(Channel.S, Smoothing(SmoothingKind.GAUSSIAN, 8))
    growing = SegmentationConfig.region_growing(Channel.B, 48, remove_vignette=False)
    assert otsu.describe() == {"metodo": "otsu", "filtro": "gaussiano", "param": 8, "vinheta": True, "tolerancia": 0}
    assert growing.describe() == {
        "metodo": "crescimento",
        "filtro": "nenhum",
        "param": 0,
        "vinheta": False,
        "tolerancia": 48,
    }


def test_config_json_round_trip_with_the_committed_final_configuration():
    path = Path("resultados_segmentacao/configuracao_final.json")
    if not path.exists():
        return
    data = json.loads(path.read_text())
    for method in ("otsu", "crescimento"):
        config = SegmentationConfig.from_json_dict(method, data[method])
        assert config.to_json_dict() == data[method]
    assert SegmentationConfig.from_json_dict("otsu", data["otsu"]) == SELECTED_SEGMENTATION


# ============================================================================
# Dataset
# ============================================================================
def write_pair(folder: Path, name: str, image_shape=(10, 10), reference_value=MASK_ON, reference_shape=(10, 10)):
    cv2.imwrite(str(folder / f"{name}.jpg"), np.zeros((*image_shape, 3), np.uint8))
    cv2.imwrite(str(folder / f"{name}_segmentation.png"), np.full(reference_shape, reference_value, np.uint8))


def test_load_and_validate_pairs():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        write_pair(folder, "ISIC_0000001")
        write_pair(folder, "ISIC_0000002", reference_value=128)  # referência não binária
        write_pair(folder, "ISIC_0000003", reference_shape=(5, 5))  # tamanhos diferentes
        cv2.imwrite(str(folder / "ISIC_0000004.jpg"), np.zeros((10, 10, 3), np.uint8))  # sem referência
        pairs = load_pairs(folder, folder)
        assert list(pairs[Column.ID]) == ["ISIC_0000001", "ISIC_0000002", "ISIC_0000003"]
        assert validate_pairs(pairs) == ["ISIC_0000002", "ISIC_0000003"]


def populated_cache(folder: str, produced: list[str]):
    """Cache temporário com uma imagem processada; `produced` registra quantas vezes `produce` foi chamada."""
    pairs = pd.DataFrame([{Column.ID: "ISIC_0000001", Column.IMAGE: "", Column.MASK: ""}])
    image, reference = synthetic_image(30, 8)

    def produce(row):
        produced.append(row[Column.ID])
        return {Version.HAIRLESS: image, Version.REFERENCE: reference}

    cache = PreprocessedCache(folder)
    versions = [Version.HAIRLESS, Version.REFERENCE]
    return cache, pairs, produce, versions, (image, reference)


def test_cache_populates_only_what_is_missing():
    produced = []
    with tempfile.TemporaryDirectory() as folder:
        cache, pairs, produce, versions, _ = populated_cache(folder, produced)
        assert cache.populate("validacao", pairs, produce, versions) == 1
        assert cache.populate("validacao", pairs, produce, versions) == 0
    assert produced == ["ISIC_0000001"]


def test_cache_reads_back_what_was_written():
    with tempfile.TemporaryDirectory() as folder:
        cache, pairs, produce, versions, (image, reference) = populated_cache(folder, [])
        cache.populate("validacao", pairs, produce, versions)
        assert np.array_equal(cache.read("validacao", "ISIC_0000001", Version.HAIRLESS), image)
        assert np.array_equal(cache.read("validacao", "ISIC_0000001", Version.REFERENCE), reference)
        assert cache.path("validacao", "ISIC_0000001", Version.HAIRLESS).name == "ISIC_0000001_sem_pelos.png"


def test_version_knows_which_versions_are_color_images():
    assert Version.HAIRLESS.is_color and Version.STANDARDIZED.is_color
    assert not any(v.is_color for v in (Version.HAIR_MASK, Version.REFERENCE, Version.RAW_MASK))


# ============================================================================
# Pipeline completo
# ============================================================================
def test_full_workflow_goes_from_the_original_image_to_the_measures():
    image, reference = synthetic_image()
    workflow = full_workflow().validate()
    steps = list(workflow.steps(Sample(image=image, reference=reference)))
    assert [step.name for step in steps] == ["Pré-processamento", "Segmentação otsu (S)", "Pós-processamento"]
    final = steps[-1].context
    assert final.measures is not None and final.metrics().dice > 0.9
    assert steps[1].context.measures is None and steps[1].context.threshold is not None


# ============================================================================
# Fontes de dados e pares
# ============================================================================
def make_zip(folder: Path, name: str, member: str = "ISIC_0000001.jpg") -> Path:
    """ZIP com uma pasta `<name>/` contendo uma imagem pequena."""
    archive = folder / f"{name}.zip"
    image = folder / "tmp.jpg"
    cv2.imwrite(str(image), np.zeros((4, 4, 3), np.uint8))
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.write(image, f"{name}/{member}")
    image.unlink()
    return archive


def test_local_source_extracts_the_zip_and_keeps_it():
    with tempfile.TemporaryDirectory() as folder:
        archive = make_zip(Path(folder), "ISIC_x")
        extracted = LocalSource(folder, log=lambda message: None).prepare("ISIC_x.zip")
        assert (extracted / "ISIC_0000001.jpg").exists() and archive.exists()


def test_local_source_reports_a_missing_zip():
    with tempfile.TemporaryDirectory() as folder:
        assert raises(FileNotFoundError, lambda: LocalSource(folder, log=lambda message: None).prepare("nada.zip"))


def test_drive_source_downloads_once_extracts_and_removes_the_zip():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        source_zip = make_zip(folder, "ISIC_x")
        downloaded = []

        def download(file_id, destination):
            downloaded.append(file_id)
            destination.write_bytes(source_zip.read_bytes())

        drive = DriveSource(folder / "drive", lambda: [{"id": "abc", "name": "ISIC_x.zip"}], download, lambda m: None)
        first, second = drive.prepare("ISIC_x.zip"), drive.prepare("ISIC_x.zip")
        assert downloaded == ["abc"] and first == second and (first / "ISIC_0000001.jpg").exists()
        assert not (folder / "drive" / "ISIC_x.zip").exists()
        assert raises(FileNotFoundError, lambda: drive.prepare("nao_existe.zip"))


class FakeDriveService:
    """Imita a cadeia `service.files().list(...).execute()` da API do Drive."""

    def __init__(self, files):
        self.files_listed, self.queries = files, []

    def files(self):
        return self

    def list(self, **kwargs):
        self.queries.append(kwargs)
        return self

    def execute(self):
        return {"files": self.files_listed}


def test_drive_listing_queries_the_folder_and_reports_sizes():
    service = FakeDriveService([{"id": "1", "name": "a.zip", "size": str(3 * 1024**2)}])
    messages = []
    files = _list_drive_files(service, "PASTA", messages.append)
    assert files == service.files_listed and "'PASTA' in parents" in service.queries[0]["q"]
    assert messages == ["      3.00 MB | a.zip", "\nTotal de arquivos: 1"]


def test_prepare_enabled_only_touches_the_enabled_subsets():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        make_zip(folder, "imgs"), make_zip(folder, "refs")
        subsets = [Subset("validacao", "imgs", "refs"), Subset("teste", "ausente_a", "ausente_b", enabled=False)]
        prepared = prepare_enabled(LocalSource(folder, log=lambda message: None), subsets)
        assert list(prepared) == ["validacao"] and all(path.exists() for path in prepared["validacao"])


def test_isic_subsets_default_to_validation_only():
    enabled = {subset.name: subset.enabled for subset in isic_subsets()}
    assert enabled == {"validacao": True, "treinamento": False, "teste": False}
    assert isic_subsets(training=True)[1].enabled


def test_load_valid_pairs_joins_enabled_subsets_and_drops_invalid_pairs():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        images, references = folder / "imgs", folder / "refs"
        images.mkdir(), references.mkdir()
        write_pair(images, "ISIC_0000001")
        write_pair(images, "ISIC_0000002", reference_value=128)  # referência não binária
        for reference in images.glob("*_segmentation.png"):
            reference.rename(references / reference.name)
        subsets = [Subset("validacao", "imgs", "refs"), Subset("teste", "nao_usado", "nao_usado", enabled=False)]
        messages = []
        pairs = load_valid_pairs(LocalSource(folder, log=lambda m: None), subsets, log=messages.append)
        assert list(pairs[Column.ID]) == ["ISIC_0000001"] and set(pairs[Column.SUBSET]) == {"validacao"}
        assert messages == ["validacao   : 1 pares válidos | 1 descartados"]


# ============================================================================
# Configurações de segmentação e arquivo final
# ============================================================================
def test_config_grid_size():
    grid = config_grid([None, Smoothing(SmoothingKind.GAUSSIAN, 1)], [False, True], [12, 20])
    assert len(grid) == 2 * 2 * (1 + 2) * len(CANDIDATE_CHANNELS)
    assert len(set(grid)) == len(grid)  # configurações são imutáveis e comparáveis


def test_config_grid_order_is_smoothing_then_vignette_then_method_then_channel():
    grid = config_grid([None, Smoothing(SmoothingKind.GAUSSIAN, 1)], [False, True], [12, 20])
    first = [(c.method, c.channel, c.tolerance) for c in grid[:6]]
    assert first == [(Method.OTSU, ch, None) for ch in CANDIDATE_CHANNELS] + [
        (Method.REGION_GROWING, ch, 12) for ch in CANDIDATE_CHANNELS
    ]
    assert not grid[0].remove_vignette and grid[12].remove_vignette and grid[0].smoothing is None


def committed_grid_smoothings() -> list[Smoothing | None]:
    """Suavizações da primeira rodada de experimentos da Parte 2."""
    gaussian = [Smoothing(SmoothingKind.GAUSSIAN, p) for p in (1, 2, 4)]
    median = [Smoothing(SmoothingKind.MEDIAN, p) for p in (5, 7, 9)]
    return [None, *gaussian, *median]


def test_config_grid_matches_the_committed_experiments():
    path = Path("resultados_segmentacao/experimentos.csv")
    if not path.exists():
        return
    table = pd.read_csv(path)
    first = table[table["id"] == table["id"].iloc[0]]
    expected = [({k: row[k] for k in DESCRIBE_COLUMNS}, row["canal"]) for _, row in first.iterrows()]
    grid = config_grid(committed_grid_smoothings(), [False, True], [12, 20, 36])
    assert [(c.describe(), c.channel.label) for c in grid] == expected


def test_preprocessing_config_json_round_trip():
    data = SELECTED_PREPROCESSING.to_json_dict()
    assert data == {
        "tamanho": 1024, "kernel_size": 9, "threshold": 40, "radius": 1, "formato": "rect", "metodo": "navier_stokes"
    }  # fmt: skip
    assert PreprocessingConfig.from_json_dict(data) == SELECTED_PREPROCESSING


def test_final_configuration_matches_the_committed_file_byte_for_byte():
    path = Path("resultados_segmentacao/configuracao_final.json")
    if not path.exists():
        return
    assert FinalConfiguration.load(path) == FINAL_CONFIGURATION
    with tempfile.TemporaryDirectory() as folder:
        FINAL_CONFIGURATION.save(Path(folder) / "saida.json")
        assert (Path(folder) / "saida.json").read_bytes() == path.read_bytes()


def test_final_configuration_picks_the_chosen_method():
    assert FINAL_CONFIGURATION.final == SELECTED_SEGMENTATION
    growing = replace(FINAL_CONFIGURATION, final_method=Method.REGION_GROWING)
    assert growing.final == SELECTED_REGION_GROWING and growing.final.tolerance == 48


# ============================================================================
# Experimentos: amostras, avaliação e ciclo de vida
# ============================================================================
def sample_set_in(folder: str, ids=("ISIC_0000001", "ISIC_0000002")) -> SampleSet:
    """Cache temporário com imagens sintéticas em todas as versões usadas pelos experimentos."""
    cache = PreprocessedCache(folder)
    image, reference = synthetic_image(60, 15)
    for image_id in ids:
        cache.write("validacao", image_id, Version.HAIRLESS, image)
        cache.write("validacao", image_id, Version.STANDARDIZED, image // 2)
        cache.write("validacao", image_id, Version.REFERENCE, reference)
        cache.write("validacao", image_id, Version.RAW_MASK, reference)
    return SampleSet(cache, "validacao", ids, mask_version=Version.RAW_MASK)


def test_sample_set_builds_samples_from_the_cache_and_reads_each_version_once():
    with tempfile.TemporaryDirectory() as folder:
        data = sample_set_in(folder)
        assert list(data.samples) == data.ids and data.samples["ISIC_0000001"].mask is not None
        assert data.read(Version.HAIRLESS) is data.read(Version.HAIRLESS)  # lida do disco uma só vez
        with_hair = data.build(Version.STANDARDIZED)  # sem máscara de partida
        assert with_hair["ISIC_0000001"].mask is None
        assert (with_hair["ISIC_0000001"].image == data.images["ISIC_0000001"] // 2).all()


def two_candidates() -> list[Candidate]:
    return [
        Candidate(refinement([]), {"canal": "X", "versao": "sem_pelos"}),
        Candidate(refinement([FillHoles()]), {"canal": "Y", "versao": "sem_pelos"}),
    ]


def test_evaluate_candidates_columns_and_row_order():
    with tempfile.TemporaryDirectory() as folder:
        data = sample_set_in(folder)
        table = evaluate_candidates(data.samples, two_candidates(), BASIC_METRICS, time_column="tempo_s")
        assert list(table.columns) == [
            "id", "canal", "versao", "tempo_s", "dice", "jaccard", "sensibilidade", "especificidade"
        ]  # fmt: skip
        assert list(table["id"]) == ["ISIC_0000001"] * 2 + ["ISIC_0000002"] * 2  # amostra a amostra
        assert list(table["canal"]) == ["X", "Y", "X", "Y"]


def test_evaluate_candidates_times_only_when_asked_and_defaults_to_all_metrics():
    with tempfile.TemporaryDirectory() as folder:
        data = sample_set_in(folder)
        timed = evaluate_candidates(data.samples, two_candidates(), time_column="tempo_s")
        plain = evaluate_candidates(data.samples, two_candidates())
        assert (timed["tempo_s"] > 0).all() and "tempo_s" not in plain.columns
        assert list(plain.columns[-6:]) == list(METRIC_COLUMNS.values())


def test_sample_set_evaluate_uses_the_basic_metrics():
    with tempfile.TemporaryDirectory() as folder:
        data = sample_set_in(folder)
        table = data.evaluate(refinement([]))
        assert list(table.columns) == ["id", "dice", "jaccard", "sensibilidade", "especificidade"]
        assert np.allclose(data.dice_per_image(refinement([])), 1)


class RecordingExperiment(Experiment):
    name, title = "gravador", "Experimento de teste"
    plot_files = ("gravador.csv",)
    phases: ClassVar[list[str]] = []

    def prepare(self, context):
        super().prepare(context)
        self.phases.append("prepare")

    def load(self, context):
        self.phases.append("load")
        return super().load(context)

    def execute(self, context):
        self.phases.append("execute")
        return context.with_tables({"gravador.csv": pd.DataFrame({"x": [1, 2, 3]})})

    def plot(self, context):
        self.phases.append(f"plot({len(context.tables['gravador.csv'])})")


def test_experiment_machine_is_valid_and_has_the_documented_phases():
    machine = RecordingExperiment(None, Path(".")).machine().validate()
    assert list(machine.states) == ["PREPARAR", "CARREGAR", "EXECUTAR", "AGREGAR", "SALVAR", "PLOTAR"]


def test_experiment_runs_all_phases_then_replots_from_the_saved_csv():
    with tempfile.TemporaryDirectory() as folder:
        RecordingExperiment.phases.clear()
        RecordingExperiment(None, Path(folder)).run()
        assert RecordingExperiment.phases == ["prepare", "execute", "plot(3)"]
        assert (Path(folder) / "gravador.csv").exists()
        RecordingExperiment.phases.clear()
        RecordingExperiment(None, Path(folder)).run(replot=True)
        assert RecordingExperiment.phases == ["prepare", "load", "plot(3)"]


def test_run_experiment_only_replots_when_the_csvs_exist_and_rerun_is_off():
    with tempfile.TemporaryDirectory() as folder:
        steps = []
        for rerun in (False, False, True):
            RecordingExperiment.phases.clear()
            run_experiment(RecordingExperiment, None, folder, rerun)
            steps.append(RecordingExperiment.phases[1])
        assert steps == ["execute", "load", "execute"]
        assert not can_replot(RecordingExperiment, Path(folder) / "outra") and can_replot(
            RecordingExperiment, Path(folder)
        )


def test_save_figure_does_not_depend_on_the_screen_dpi():
    saved = []
    with tempfile.TemporaryDirectory() as folder:
        for screen_dpi in (100, 110):
            figure, ax = plt.subplots(figsize=(4, 3), dpi=screen_dpi)
            ax.plot([0, 1, 2], [1, 0, 2])
            ax.set_title("título")
            save_figure(figure, Path(folder) / f"{screen_dpi}.png", dpi=80)
            saved.append(cv2.imread(str(Path(folder) / f"{screen_dpi}.png")))
    assert saved[0].shape == saved[1].shape and np.array_equal(saved[0], saved[1])


# ============================================================================
# Parte 1: padronização, detector de pelos, baseline e relatórios
# ============================================================================
def image_with_hair_line() -> np.ndarray:
    image = np.full((120, 160, 3), SKIN_BGR, np.uint8)
    cv2.line(image, (10, 60), (150, 60), (20, 20, 20), 2)
    return image


def test_standardize_image_matches_the_state_and_keeps_the_aspect():
    image = np.random.default_rng(1).integers(0, 256, (300, 600, 3), dtype=np.uint8)
    small = standardize_image(image, 100)
    assert small.shape == (50, 100, 3)
    assert np.array_equal(small, Standardize(100).execute(Sample(image=image)).image)


def test_standardize_image_enlarges_with_linear_interpolation():
    image = np.zeros((40, 80, 3), np.uint8)
    assert standardize_image(image, 160).shape == (80, 160, 3)


def test_hair_analysis_exposes_the_detection_steps():
    image = image_with_hair_line()
    remover = RemoveHair(SELECTED_PREPROCESSING)
    analysis = remover.analyze(image)
    assert np.array_equal(analysis.gray, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    assert np.array_equal(analysis.blackhat, cv2.subtract(analysis.closing, analysis.gray))
    assert analysis.closing[60, 80] >= analysis.gray[60, 80] and analysis.hair_mask[60, 80] == MASK_ON
    assert np.array_equal(remover.detect(image), analysis.hair_mask)


def test_skip_hair_removal_keeps_the_image_and_returns_an_empty_mask():
    image = image_with_hair_line()
    result = hair_removal_machine(None).execute(Sample(image=image))
    assert np.array_equal(result.image, image) and result.hair_mask.shape == image.shape[:2]
    assert not result.hair_mask.any() and result.hair_mask.dtype == np.uint8


def test_hair_removal_machine_runs_the_configured_removal():
    image = image_with_hair_line()
    result = hair_removal_machine(SELECTED_PREPROCESSING).execute(Sample(image=image))
    assert result.hair_mask[60, 80] == MASK_ON and np.abs(result.image[60, 80].astype(int) - SKIN_BGR).max() < 10


def test_initial_preprocessing_is_the_starting_point_of_the_experiments():
    initial = INITIAL_PREPROCESSING
    assert (initial.kernel_size, initial.threshold, initial.radius) == (17, 10, 3)
    assert initial.element_shape is ElementShape.RECTANGLE and initial.method is InpaintMethod.TELEA


def test_preprocessing_config_json_without_size_round_trips():
    data = INITIAL_PREPROCESSING.to_json_dict(with_size=False)
    assert list(data) == ["kernel_size", "threshold", "radius", "formato", "metodo"]
    assert PreprocessingConfig.from_json_dict(data) == INITIAL_PREPROCESSING


def test_load_pairs_reports_the_counts():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        write_pair(folder, "ISIC_0000001")
        cv2.imwrite(str(folder / "ISIC_0000002.jpg"), np.zeros((4, 4, 3), np.uint8))  # sem referência
        messages = []
        pairs = load_pairs(folder, folder, log=messages.append)
        assert len(pairs) == 1
        assert messages == [
            "Total de imagens: 2", "Total de máscaras: 1", "Pares encontrados: 1", "Imagens sem máscara: 1"
        ]  # fmt: skip


def test_inspect_pairs_reports_each_check():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        write_pair(folder, "ISIC_0000001")
        write_pair(folder, "ISIC_0000002", reference_value=128)
        write_pair(folder, "ISIC_0000003", reference_shape=(5, 5))
        report = inspect_pairs(load_pairs(folder, folder))
        assert list(report.columns) == [
            "id", "imagem_valida", "mascara_valida", "mesmas_dimensoes", "mascara_binaria", "altura", "largura", "valido"
        ]  # fmt: skip
        assert list(report["valido"]) == [True, False, False]
        assert list(report["mascara_binaria"]) == [True, False, True] and list(report["mesmas_dimensoes"]) == [
            True,
            True,
            False,
        ]
        assert report.loc[0, ["altura", "largura"]].tolist() == [10, 10]


def test_evaluate_candidates_accepts_tuple_keys_custom_labels_and_scores():
    samples = {
        ("ISIC_1", 5): Sample(mask=np.full((4, 4), MASK_ON, np.uint8)),
        ("ISIC_1", 15): Sample(mask=np.zeros((4, 4), np.uint8)),
    }
    candidates = [Candidate(refinement([]), {"metodo": "a"}), Candidate(refinement([FillHoles()]), {"metodo": "b"})]

    def label(key):
        return {"id": key[0], "quantidade": key[1]}

    def score(key, sample, result):
        return {"area": int(np.count_nonzero(result.mask))}

    table = evaluate_candidates(samples, candidates, time_column="tempo", label=label, score=score)
    assert list(table.columns) == ["id", "quantidade", "metodo", "tempo", "area"]
    assert list(table["quantidade"]) == [5, 5, 15, 15] and list(table["metodo"]) == ["a", "b", "a", "b"]
    assert list(table["area"]) == [16, 16, 0, 0] and (table["tempo"] >= 0).all()


if __name__ == "__main__":
    tests = {name: function for name, function in sorted(globals().items()) if name.startswith("test_")}
    for name, function in tests.items():
        function()
        print("ok ", name)
    print(f"\n{len(tests)} testes passaram")
