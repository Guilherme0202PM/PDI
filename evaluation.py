"""Avaliação de máscaras de segmentação contra a referência da ISIC e sobreposição de contornos."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import cv2
import numpy as np

EPS = 1e-9  # evita divisão por zero nas métricas
JACCARD_THRESHOLD = 0.65  # métrica oficial do ISIC 2018 Task 1: Jaccard abaixo disso vale 0
DEFAULT_OVERLAY_THICKNESS = 3

# Colunas de saída (em português, como nos CSVs do relatório) de cada campo da dataclass
METRIC_COLUMNS = {
    "dice": "dice",
    "jaccard": "jaccard",
    "jaccard_threshold": "jaccard_limiar",
    "sensitivity": "sensibilidade",
    "specificity": "especificidade",
    "accuracy": "acuracia",
}
ALL_METRICS = tuple(METRIC_COLUMNS)
BASIC_METRICS = ("dice", "jaccard", "sensitivity", "specificity")  # conjunto usado na Parte 3


class Color:
    """Cores RGB dos contornos desenhados sobre as imagens."""

    GREEN, RED, BLUE, YELLOW = (0, 255, 0), (255, 0, 0), (0, 120, 255), (255, 255, 0)


COUNT_COLUMNS = {"tp": "vp", "fp": "fp", "fn": "fn", "tn": "vn"}
RATE_COLUMNS = {"precision": "precisao", "false_positive_rate": "taxa_fp", "false_negative_rate": "taxa_fn"}
DISTANCE_COLUMNS = {"hd95": "hd95", "relative_hd95": "hd95_rel"}
HD_PERCENTILE = 95
BOUNDARY_KERNEL = np.ones((3, 3), np.uint8)


class ErrorLabel:
    TN, TP, FP, FN = 0, 1, 2, 3


@dataclass(frozen=True)
class ConfusionCounts:
    tp: int
    fp: int
    fn: int
    tn: int

    @classmethod
    def from_masks(cls, predicted: np.ndarray, reference: np.ndarray) -> ConfusionCounts:
        p, g = predicted > 0, reference > 0
        return cls(
            tp=int(np.count_nonzero(p & g)),
            fp=int(np.count_nonzero(p & ~g)),
            fn=int(np.count_nonzero(~p & g)),
            tn=int(np.count_nonzero(~p & ~g)),
        )

    def __add__(self, other: ConfusionCounts) -> ConfusionCounts:
        return ConfusionCounts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn)

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def dice(self) -> float:
        return 2 * self.tp / (2 * self.tp + self.fp + self.fn + EPS)

    @property
    def jaccard(self) -> float:
        return self.tp / (self.tp + self.fp + self.fn + EPS)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp + EPS)

    @property
    def sensitivity(self) -> float:
        return self.tp / (self.tp + self.fn + EPS)

    @property
    def specificity(self) -> float:
        return self.tn / (self.tn + self.fp + EPS)

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / (self.total + EPS)

    @property
    def false_positive_rate(self) -> float:
        return self.fp / (self.fp + self.tn + EPS)

    @property
    def false_negative_rate(self) -> float:
        return self.fn / (self.fn + self.tp + EPS)

    def as_dict(self) -> dict[str, int]:
        return {COUNT_COLUMNS[name]: getattr(self, name) for name in COUNT_COLUMNS}

    def rates(self) -> dict[str, float]:
        return {RATE_COLUMNS[name]: float(getattr(self, name)) for name in RATE_COLUMNS}


@dataclass(frozen=True)
class SegmentationMetrics:
    """Comparação pixel a pixel entre a máscara predita e a de referência."""

    dice: float
    jaccard: float
    jaccard_threshold: float
    sensitivity: float
    specificity: float
    accuracy: float

    @classmethod
    def from_masks(cls, predicted: np.ndarray, reference: np.ndarray) -> SegmentationMetrics:
        return cls.from_counts(ConfusionCounts.from_masks(predicted, reference))

    @classmethod
    def from_counts(cls, counts: ConfusionCounts) -> SegmentationMetrics:
        jaccard = counts.jaccard
        return cls(
            dice=counts.dice,
            jaccard=jaccard,
            jaccard_threshold=jaccard if jaccard >= JACCARD_THRESHOLD else 0.0,
            sensitivity=counts.sensitivity,
            specificity=counts.specificity,
            accuracy=counts.accuracy,
        )

    def as_dict(self, metrics: Sequence[str] = ALL_METRICS) -> dict[str, float]:
        """Métricas escolhidas, com as colunas de saída em português (na ordem de `metrics`)."""
        return {METRIC_COLUMNS[name]: float(getattr(self, name)) for name in metrics}

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return tuple(campo.name for campo in fields(cls))


def dice_coefficient(predicted: np.ndarray, reference: np.ndarray) -> float:
    return ConfusionCounts.from_masks(predicted, reference).dice


def jaccard_index(predicted: np.ndarray, reference: np.ndarray) -> float:
    return ConfusionCounts.from_masks(predicted, reference).jaccard


def boundary(mask: np.ndarray) -> np.ndarray:
    filled = (mask > 0).astype(np.uint8)
    eroded = cv2.erode(filled, BOUNDARY_KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (filled - eroded).astype(bool)


def distances_to(target_boundary: np.ndarray, source_boundary: np.ndarray) -> np.ndarray:
    distance_map = cv2.distanceTransform((~target_boundary).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return distance_map[source_boundary]


def image_diagonal(shape: tuple[int, ...]) -> float:
    return float(np.hypot(shape[0], shape[1]))


def hausdorff_95(predicted: np.ndarray, reference: np.ndarray) -> float:
    predicted_edge, reference_edge = boundary(predicted), boundary(reference)
    if not predicted_edge.any() and not reference_edge.any():
        return 0.0
    if not predicted_edge.any() or not reference_edge.any():
        return image_diagonal(predicted.shape)
    distances = np.concatenate(
        [distances_to(reference_edge, predicted_edge), distances_to(predicted_edge, reference_edge)]
    )
    return float(np.percentile(distances, HD_PERCENTILE))


@dataclass(frozen=True)
class MaskEvaluation:
    counts: ConfusionCounts
    hd95: float
    diagonal: float

    @classmethod
    def from_masks(cls, predicted: np.ndarray, reference: np.ndarray, with_distance: bool = True) -> MaskEvaluation:
        distance = hausdorff_95(predicted, reference) if with_distance else float("nan")
        return cls(ConfusionCounts.from_masks(predicted, reference), distance, image_diagonal(predicted.shape))

    @property
    def metrics(self) -> SegmentationMetrics:
        return SegmentationMetrics.from_counts(self.counts)

    @property
    def relative_hd95(self) -> float:
        return self.hd95 / self.diagonal

    def as_dict(self) -> dict[str, float]:
        distances = {DISTANCE_COLUMNS[name]: float(getattr(self, name)) for name in DISTANCE_COLUMNS}
        return {**self.counts.as_dict(), **self.metrics.as_dict(), **self.counts.rates(), **distances}


def error_map(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    p, g = predicted > 0, reference > 0
    labels = np.full(p.shape, ErrorLabel.TN, np.uint8)
    labels[p & g] = ErrorLabel.TP
    labels[p & ~g] = ErrorLabel.FP
    labels[~p & g] = ErrorLabel.FN
    return labels


def overlay_contours(
    image_bgr: np.ndarray,
    layers: Sequence[tuple[np.ndarray, tuple[int, int, int]]],
    thickness: int = DEFAULT_OVERLAY_THICKNESS,
) -> np.ndarray:
    """Imagem RGB com o contorno externo de cada máscara, desenhado na ordem das camadas."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).copy()
    for mask, color in layers:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contours, -1, color, thickness)
    return rgb
