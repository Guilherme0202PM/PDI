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
        p, g = predicted > 0, reference > 0
        tp, fp = np.count_nonzero(p & g), np.count_nonzero(p & ~g)
        fn, tn = np.count_nonzero(~p & g), np.count_nonzero(~p & ~g)
        jaccard = tp / (tp + fp + fn + EPS)
        return cls(
            dice=2 * tp / (2 * tp + fp + fn + EPS),
            jaccard=jaccard,
            jaccard_threshold=jaccard if jaccard >= JACCARD_THRESHOLD else 0.0,
            sensitivity=tp / (tp + fn + EPS),
            specificity=tn / (tn + fp + EPS),
            accuracy=(tp + tn) / (tp + tn + fp + fn + EPS),
        )

    def as_dict(self, metrics: Sequence[str] = ALL_METRICS) -> dict[str, float]:
        """Métricas escolhidas, com as colunas de saída em português (na ordem de `metrics`)."""
        return {METRIC_COLUMNS[name]: float(getattr(self, name)) for name in metrics}

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return tuple(campo.name for campo in fields(cls))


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
