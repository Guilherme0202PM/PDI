"""Parte 3: pós-processamento, contorno e caracterização geométrica da lesão.

Entrada: a `Sample` com a máscara bruta produzida pela Parte 2. Tudo é vetorizado em NumPy/OpenCV;
não há laços sobre pixels nem sobre pontos do contorno.

O fluxo é uma máquina de estados (`state_machine.py`) sobre o mesmo contexto das Partes 1 e 2 (`Sample`):

    refinamento (abertura, fechamento, buracos, região) → suavização do contorno → medidas

    sample = Sample(image=..., reference=..., mask=mascara_do_otsu)
    for step in SELECTED_CONFIG.workflow().steps(sample):
        print(step.name, step.context.mask.sum())

    # pipeline completo, das imagens originais às medidas (base para a Parte 4)
    result = full_workflow().execute(Sample(image=bgr, reference=gt))
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from typing import ClassVar

import cv2
import numpy as np

from preprocessing import (
    BINARY_THRESHOLD,
    MASK_ON,
    PREPROCESSING,
    ElementShape,
    Sample,
    extract_contour,
)
from segmentation import SELECTED_SEGMENTATION, SegmentationConfig
from state_machine import State, StateMachine

# ----------------------------------------------------------------------------
# Constantes
# ----------------------------------------------------------------------------
CONNECTIVITY = 8  # vizinhança dos componentes conexos
DEFAULT_ELEMENT_SIZE = 9  # lado do elemento estruturante (px)
DEFAULT_MIN_FRACTION = 0.1  # área mínima de um componente candidato, relativa ao maior
N_POINTS = 512  # amostras do contorno (reamostragem por comprimento de arco)
HF_ENERGY_K0 = 8  # menor harmônico considerado "alta frequência"
FRAME_THICKNESS = 1  # moldura de fundo usada no preenchimento de buracos
BACKGROUND_SEED = (0, 0)  # canto da moldura de onde o fundo é inundado
OPENCV_CONTOUR_SHAPE = (-1, 1, 2)


# Nomes das colunas nos CSVs: ficam em português, como o restante do relatório
ASYMMETRY_COLUMNS = {
    "major_axis": "assim_eixo_maior",
    "minor_axis": "assim_eixo_menor",
    "rotation_180": "assim_rot180",
    "mean": "assim_media",
}
IRREGULARITY_COLUMNS = {
    "area": "area",
    "perimeter": "perimetro",
    "compactness": "compacidade",
    "solidity": "solidez",
    "convexity": "convexidade",
    "hf_energy": "energia_hf",
}


def _as_columns(instance, columns: dict[str, str]) -> dict[str, float]:
    """Campos da dataclass renomeados para as colunas de saída, na ordem de declaração."""
    return {columns[campo.name]: getattr(instance, campo.name) for campo in fields(instance)}


# ----------------------------------------------------------------------------
# Contorno: extração, reamostragem e técnicas de suavização (funções puras)
# ----------------------------------------------------------------------------
def resample(contour: np.ndarray, n: int = N_POINTS) -> np.ndarray:
    """Reamostra o contorno fechado em n pontos igualmente espaçados em comprimento de arco."""
    closed = np.vstack([contour, contour[:1]])
    length = np.r_[0.0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
    target_positions = np.linspace(0, length[-1], n, endpoint=False)
    return np.stack(
        [np.interp(target_positions, length, closed[:, 0]), np.interp(target_positions, length, closed[:, 1])], axis=1
    )


def _to_complex(contour: np.ndarray) -> np.ndarray:
    return contour[:, 0] + 1j * contour[:, 1]


def _from_complex(z: np.ndarray) -> np.ndarray:
    return np.stack([z.real, z.imag], axis=1)


def _harmonic_indices(n: int) -> np.ndarray:
    """Índice de harmônico (inteiro, com sinal) de cada coeficiente da FFT de n amostras."""
    return np.fft.fftfreq(n, d=1 / n)


def smooth_gaussian(contour: np.ndarray, sigma: float) -> np.ndarray:
    """Filtro gaussiano circular (σ em amostras) nas coordenadas, feito no domínio da frequência."""
    z = _to_complex(resample(contour))
    frequency = np.fft.fftfreq(len(z))
    return _from_complex(np.fft.ifft(np.fft.fft(z) * np.exp(-2 * np.pi**2 * sigma**2 * frequency**2)))


def smooth_fourier(contour: np.ndarray, harmonics: int) -> np.ndarray:
    """Descritores de Fourier: mantém só os |k| <= harmonicos (corte abrupto, passa-baixas ideal)."""
    z = _to_complex(resample(contour))
    return _from_complex(np.fft.ifft(np.fft.fft(z) * (np.abs(_harmonic_indices(len(z))) <= harmonics)))


def smooth_polygon(contour: np.ndarray, epsilon: float) -> np.ndarray:
    """Douglas-Peucker: simplifica o contorno por um polígono com tolerância epsilon (px)."""
    points = contour.astype(np.float32).reshape(OPENCV_CONTOUR_SHAPE)
    return cv2.approxPolyDP(points, epsilon, True)[:, 0, :].astype(np.float64)


def rasterize(contour: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(contour).astype(np.int32).reshape(OPENCV_CONTOUR_SHAPE)], MASK_ON)
    return mask


# ----------------------------------------------------------------------------
# Medidas de assimetria e de irregularidade da borda
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Asymmetry:
    """1 − IoU entre a lesão e seus espelhos (0 = simétrica, 1 = totalmente assimétrica)."""

    major_axis: float
    minor_axis: float
    rotation_180: float
    mean: float

    def as_dict(self) -> dict[str, float]:
        return _as_columns(self, ASYMMETRY_COLUMNS)


@dataclass(frozen=True)
class Irregularity:
    area: float
    perimeter: float
    compactness: float  # P² / (4πA): 1 para um círculo
    solidity: float  # A / área do casco convexo
    convexity: float  # perímetro do casco / P
    hf_energy: float  # fração da energia de Fourier nos harmônicos altos

    def as_dict(self) -> dict[str, float]:
        return _as_columns(self, IRREGULARITY_COLUMNS)


@dataclass(frozen=True)
class Measures:
    asymmetry: Asymmetry
    irregularity: Irregularity

    def as_dict(self) -> dict[str, float]:
        return {**self.asymmetry.as_dict(), **self.irregularity.as_dict()}


def align_to_principal_axes(mask: np.ndarray) -> np.ndarray:
    """Recorta a lesão e a coloca num canvas ímpar, com o centroide no centro e o eixo maior na horizontal."""
    x, y, width, height = cv2.boundingRect((mask > 0).astype(np.uint8))
    crop = mask[y : y + height, x : x + width]
    moments = cv2.moments(crop, binaryImage=True)
    centroid = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
    angle = 0.5 * np.arctan2(2 * moments["mu11"], moments["mu20"] - moments["mu02"])  # eixo maior
    side = int(np.ceil(np.hypot(width, height))) | 1
    rotation = cv2.getRotationMatrix2D(tuple(centroid), np.degrees(angle), 1.0)
    rotation[:, 2] += (side - 1) / 2 - centroid
    return cv2.warpAffine(crop, rotation, (side, side), flags=cv2.INTER_LINEAR) > BINARY_THRESHOLD


def _jaccard_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1)


def asymmetry(mask: np.ndarray) -> Asymmetry:
    """Reflexão em cada eixo principal e rotação de 180° em torno do centroide."""
    a = align_to_principal_axes(mask)
    major_flip, minor_flip = _jaccard_distance(a, a[::-1, :]), _jaccard_distance(a, a[:, ::-1])
    return Asymmetry(major_flip, minor_flip, _jaccard_distance(a, a[::-1, ::-1]), (major_flip + minor_flip) / 2)


def high_frequency_energy(contour: np.ndarray, k0: int = HF_ENERGY_K0) -> float:
    """Fração da energia dos descritores de Fourier (sem DC) nos harmônicos |k| >= k0.

    Invariante a translação, rotação e escala; é ~0 para formas lisas e cresce com o recorte da borda.
    """
    z = _to_complex(resample(contour))
    energy = np.abs(np.fft.fft(z)) ** 2
    k = np.abs(_harmonic_indices(len(z)))
    return energy[k >= k0].sum() / energy[k > 0].sum()


def irregularity(contour: np.ndarray) -> Irregularity:
    points = contour.astype(np.float32).reshape(OPENCV_CONTOUR_SHAPE)
    area, perimeter = cv2.contourArea(points), cv2.arcLength(points, True)
    hull = cv2.convexHull(points)
    return Irregularity(
        area,
        perimeter,
        compactness=perimeter**2 / (4 * np.pi * area),
        solidity=area / cv2.contourArea(hull),
        convexity=cv2.arcLength(hull, True) / perimeter,
        hf_energy=high_frequency_energy(contour),
    )


def compute_measures(sample: Sample) -> Measures:
    """Medidas de assimetria (da máscara) e de irregularidade (do contorno) da amostra."""
    return Measures(asymmetry(sample.mask), irregularity(sample.contour))


# ----------------------------------------------------------------------------
# Refinamento da máscara: cada etapa é um estado da máquina
# ----------------------------------------------------------------------------
class Stage(State[Sample], ABC):
    """Estado que transforma só a máscara da amostra."""

    def execute(self, sample: Sample) -> Sample:
        return sample.with_mask(self.transform(sample.mask))

    @abstractmethod
    def transform(self, mask: np.ndarray) -> np.ndarray: ...


def structuring_element(element_shape: ElementShape, size: int) -> np.ndarray:
    return cv2.getStructuringElement(element_shape.value, (size, size))


@dataclass(frozen=True)
class _Morphological(Stage):
    size: int = DEFAULT_ELEMENT_SIZE
    element_shape: ElementShape = ElementShape.ELLIPSE
    operation: ClassVar[int]
    label: ClassVar[str]

    @property
    def name(self) -> str:
        return f"{self.label} {self.element_shape.label} {self.size}x{self.size}"

    def transform(self, mask: np.ndarray) -> np.ndarray:
        return cv2.morphologyEx(mask, self.operation, structuring_element(self.element_shape, self.size))


class Opening(_Morphological):
    operation, label = cv2.MORPH_OPEN, "Abertura"


class Closing(_Morphological):
    operation, label = cv2.MORPH_CLOSE, "Fechamento"


class FillHoles(Stage):
    """Inunda o fundo a partir de um canto da moldura; o que ele não alcança é buraco e entra na máscara."""

    @property
    def name(self) -> str:
        return "Preencher buracos"

    def transform(self, mask: np.ndarray) -> np.ndarray:
        border = FRAME_THICKNESS
        frame = cv2.copyMakeBorder(mask, border, border, border, border, cv2.BORDER_CONSTANT, value=0)
        background = frame.copy()
        cv2.floodFill(background, None, BACKGROUND_SEED, MASK_ON)
        return mask | cv2.bitwise_not(background)[border:-border, border:-border]


@dataclass(frozen=True)
class Components:
    """Componentes conexos (sem o fundo) de uma máscara."""

    labels: np.ndarray  # imagem de rótulos; o componente i tem rótulo i + 1
    areas: np.ndarray
    centroids: np.ndarray  # (n, 2) em (x, y)
    boxes: np.ndarray  # (n, 4) em (x, y, largura, altura)

    @classmethod
    def from_mask(cls, mask: np.ndarray) -> Components:
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8), connectivity=CONNECTIVITY
        )
        return cls(labels, stats[1:, cv2.CC_STAT_AREA], centroids[1:], stats[1:, : cv2.CC_STAT_AREA])

    @property
    def count(self) -> int:
        return len(self.areas)

    @property
    def shape(self) -> tuple[int, int]:
        return self.labels.shape

    def distance_to_center(self) -> np.ndarray:
        height, width = self.shape
        return np.linalg.norm(self.centroids - np.array([width, height]) / 2, axis=1)

    def touch_border(self) -> np.ndarray:
        x, y, width, height = self.boxes.T
        h, w = self.shape
        return (x == 0) | (y == 0) | (x + width == w) | (y + height == h)


class RegionCriterion(ABC):
    name: str

    @abstractmethod
    def choose(self, components: Components) -> int:
        """Índice (0-based) do componente que fica."""


class LargestCriterion(RegionCriterion):
    name = "maior"

    def choose(self, components: Components) -> int:
        return int(np.argmax(components.areas))


@dataclass(frozen=True)
class CentralCriterion(RegionCriterion):
    """Entre os componentes grandes o bastante, o de centroide mais próximo do centro da imagem.

    `avoid_border` prefere componentes que não tocam a borda; o limiar de área passa a ser relativo ao
    maior deles (hipótese descartada nos experimentos).
    """

    min_fraction: float = DEFAULT_MIN_FRACTION
    avoid_border: bool = False
    name: ClassVar[str] = "central"

    def choose(self, components: Components) -> int:
        candidates = self._candidates(components)
        areas = components.areas
        eligible = candidates & (areas >= self.min_fraction * areas[candidates].max())
        return int(np.argmin(np.where(eligible, components.distance_to_center(), np.inf)))

    def _candidates(self, components: Components) -> np.ndarray:
        all_components = np.ones(components.count, bool)
        if not self.avoid_border:
            return all_components
        free = ~components.touch_border()
        return free if free.any() else all_components


@dataclass(frozen=True)
class SelectRegion(Stage):
    """Mantém um único componente conexo."""

    criterion: RegionCriterion

    @property
    def name(self) -> str:
        return f"Selecionar região ({self.criterion.name})"

    def transform(self, mask: np.ndarray) -> np.ndarray:
        components = Components.from_mask(mask)
        if components.count == 0:
            return mask
        chosen = self.criterion.choose(components) + 1
        return ((components.labels == chosen) * MASK_ON).astype(np.uint8)


class Identity(Stage):
    """Não altera a máscara; é o refinamento "sem nenhuma etapa"."""

    @property
    def name(self) -> str:
        return "Sem refinamento"

    def transform(self, mask: np.ndarray) -> np.ndarray:
        return mask


def refinement(stages: list[Stage]) -> StateMachine[Sample]:
    """Máquina linear: as etapas rodam na ordem da lista."""
    return StateMachine.linear(stages or [Identity()], name="Refinamento")


# ----------------------------------------------------------------------------
# Suavização do contorno: cada técnica é um estado da máquina
# ----------------------------------------------------------------------------
class Smoother(State[Sample], ABC):
    """Técnica de suavização; `technique` e `parameter` identificam a técnica e a intensidade nos resultados."""

    technique: ClassVar[str]

    @property
    @abstractmethod
    def parameter(self) -> float: ...


class _ContourSmoother(Smoother):
    def execute(self, sample: Sample) -> Sample:
        contour = self.smooth_contour(sample.contour)
        return replace(sample, mask=rasterize(contour, sample.mask.shape), provided_contour=contour, measures=None)

    @abstractmethod
    def smooth_contour(self, contour: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class Gaussian(_ContourSmoother):
    sigma: float
    technique: ClassVar[str] = "gaussiano"

    @property
    def name(self) -> str:
        return f"Gaussiano (σ={self.sigma:g})"

    @property
    def parameter(self) -> float:
        return self.sigma

    def smooth_contour(self, contour: np.ndarray) -> np.ndarray:
        return smooth_gaussian(contour, self.sigma)


@dataclass(frozen=True)
class FourierDescriptors(_ContourSmoother):
    harmonics: int
    technique: ClassVar[str] = "fourier"

    @property
    def name(self) -> str:
        return f"Fourier (K={self.harmonics})"

    @property
    def parameter(self) -> float:
        return self.harmonics

    def smooth_contour(self, contour: np.ndarray) -> np.ndarray:
        return smooth_fourier(contour, self.harmonics)


@dataclass(frozen=True)
class DouglasPeucker(_ContourSmoother):
    epsilon: float
    technique: ClassVar[str] = "poligono"

    @property
    def name(self) -> str:
        return f"Douglas-Peucker (ε={self.epsilon:g})"

    @property
    def parameter(self) -> float:
        return self.epsilon

    def smooth_contour(self, contour: np.ndarray) -> np.ndarray:
        return smooth_polygon(contour, self.epsilon)


@dataclass(frozen=True)
class RasterMedian(Smoother):
    """Suavização no domínio raster: filtro de mediana sobre a máscara binária."""

    size: int
    technique: ClassVar[str] = "mediana"

    @property
    def name(self) -> str:
        return f"Mediana ({self.size})"

    @property
    def parameter(self) -> float:
        return self.size

    def execute(self, sample: Sample) -> Sample:
        return sample.with_mask(cv2.medianBlur(sample.mask, self.size | 1))


# ----------------------------------------------------------------------------
# Fluxo completo e configuração escolhida
# ----------------------------------------------------------------------------
class Measure(State[Sample]):
    """Calcula as medidas de assimetria e de irregularidade e as guarda na amostra."""

    @property
    def name(self) -> str:
        return "Medir"

    def execute(self, sample: Sample) -> Sample:
        return replace(sample, measures=compute_measures(sample))


@dataclass(frozen=True)
class SelectedConfig:
    refinement_stages: tuple[Stage, ...]
    smoother: Smoother

    def refinement(self) -> StateMachine[Sample]:
        return refinement(list(self.refinement_stages))

    def workflow(self) -> StateMachine[Sample]:
        """refinamento → suavização do contorno → medidas."""
        return StateMachine.linear([self.refinement(), self.smoother, Measure()], name="Pós-processamento")


SELECTED_CONFIG = SelectedConfig(
    refinement_stages=(Opening(9), Closing(9), FillHoles(), SelectRegion(CentralCriterion())),
    smoother=FourierDescriptors(harmonics=8),
)


def full_workflow(
    segmentation: SegmentationConfig = SELECTED_SEGMENTATION, config: SelectedConfig = SELECTED_CONFIG
) -> StateMachine[Sample]:
    """Pipeline completo: pré-processamento → segmentação → pós-processamento, numa só máquina.

    Parte da imagem original (e da referência, se houver) e termina com as medidas da lesão. É a base
    para a integração da Parte 4, que acrescenta a execução em lote, as estatísticas e os gráficos.
    """
    return StateMachine.linear([PREPROCESSING, segmentation.machine(), config.workflow()], name="Pipeline completo")
