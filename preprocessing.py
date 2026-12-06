"""Parte 1: contexto do pipeline (`Sample`) e pré-processamento (padronização e remoção de pelos).

Cada etapa é um estado da máquina de `state_machine.py` e devolve uma nova `Sample`; o pipeline completo
(pré-processamento -> segmentação -> pós-processamento) usa sempre esse mesmo contexto.

    sample = preprocess("ISIC_0012255.jpg", "ISIC_0012255_segmentation.png")
    sample.image            # imagem sem pelos, na resolução padrão
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from functools import cached_property

import cv2
import numpy as np

from evaluation import SegmentationMetrics
from state_machine import State, StateMachine

DEFAULT_SIZE = 1024  # maior lado da imagem padronizada (px)
MASK_ON = 255  # valor dos pixels da lesão nas máscaras uint8
BINARY_THRESHOLD = 127  # separa lesão de fundo na referência reamostrada
HAIR_DILATION_KERNEL = (3, 3)
HAIR_DILATION_ITERATIONS = 1


class ElementShape(Enum):
    """Forma do elemento estruturante; o valor é a flag do OpenCV."""

    RECTANGLE = cv2.MORPH_RECT
    ELLIPSE = cv2.MORPH_ELLIPSE
    CROSS = cv2.MORPH_CROSS

    @property
    def label(self) -> str:
        """Nome em português, usado nos rótulos e nas colunas de saída."""
        return SHAPE_LABELS[self]


SHAPE_LABELS = {
    ElementShape.RECTANGLE: "retangulo",
    ElementShape.ELLIPSE: "elipse",
    ElementShape.CROSS: "cruz",
}


class InpaintMethod(Enum):
    TELEA = cv2.INPAINT_TELEA
    NAVIER_STOKES = cv2.INPAINT_NS


# Nomes usados no `configuracao_final.json` (formato definido pela Parte 1)
SHAPE_JSON_KEYS = {ElementShape.RECTANGLE: "rect", ElementShape.ELLIPSE: "ellipse", ElementShape.CROSS: "cross"}
METHOD_JSON_KEYS = {InpaintMethod.TELEA: "telea", InpaintMethod.NAVIER_STOKES: "navier_stokes"}


@dataclass(frozen=True)
class PreprocessingConfig:
    size: int  # maior lado da imagem padronizada (px)
    kernel_size: int  # lado do elemento estruturante do fechamento (px)
    threshold: int  # limiar do black-hat
    radius: int  # raio do inpainting
    element_shape: ElementShape
    method: InpaintMethod

    def to_json_dict(self, with_size: bool = True) -> dict:
        """Formato dos arquivos de configuração; `with_size=False` omite `tamanho` (como em `configuracao_candidata.json`)."""
        data = {
            "kernel_size": self.kernel_size,
            "threshold": self.threshold,
            "radius": self.radius,
            "formato": SHAPE_JSON_KEYS[self.element_shape],
            "metodo": METHOD_JSON_KEYS[self.method],
        }
        return {"tamanho": self.size, **data} if with_size else data

    @classmethod
    def from_json_dict(cls, data: dict) -> PreprocessingConfig:
        shapes = {name: shape for shape, name in SHAPE_JSON_KEYS.items()}
        methods = {name: method for method, name in METHOD_JSON_KEYS.items()}
        return cls(
            size=data.get("tamanho", DEFAULT_SIZE),
            kernel_size=data["kernel_size"],
            threshold=data["threshold"],
            radius=data["radius"],
            element_shape=shapes[data["formato"]],
            method=methods[data["metodo"]],
        )


# Configuração inicial da Parte 1 (ponto de partida dos experimentos de sensibilidade)
INITIAL_PREPROCESSING = PreprocessingConfig(
    size=DEFAULT_SIZE,
    kernel_size=17,
    threshold=10,
    radius=3,
    element_shape=ElementShape.RECTANGLE,
    method=InpaintMethod.TELEA,
)

# Configuração selecionada pela Parte 1 (configuracao_candidata.json)
SELECTED_PREPROCESSING = PreprocessingConfig(
    size=DEFAULT_SIZE,
    kernel_size=9,
    threshold=40,
    radius=1,
    element_shape=ElementShape.RECTANGLE,
    method=InpaintMethod.NAVIER_STOKES,
)


def extract_contour(mask: np.ndarray) -> np.ndarray | None:
    """Contorno externo do maior componente, como array (N, 2) de (x, y); None se a máscara for vazia."""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)


@dataclass(frozen=True, eq=False)
class Sample:
    """Contexto que percorre a máquina de estados. Imutável: cada estado devolve uma nova `Sample`.

    Os campos são preenchidos aos poucos: `image` e `reference` na entrada; `image_with_hair` e `hair_mask`
    pela remoção de pelos; `channel`, `valid`, `mask`, `threshold` e `seed*` pela segmentação;
    `provided_contour` e `measures` pelo pós-processamento.
    """

    image: np.ndarray | None = None  # BGR; depois da remoção de pelos, a imagem sem pelos
    reference: np.ndarray | None = None
    image_with_hair: np.ndarray | None = None  # imagem padronizada, antes da remoção de pelos
    hair_mask: np.ndarray | None = None
    channel: np.ndarray | None = None
    valid: np.ndarray | None = None
    mask: np.ndarray | None = None
    threshold: int | None = None
    seed: tuple[int, int] | None = None
    seed_value: int | None = None
    provided_contour: np.ndarray | None = None  # contorno já suavizado (senão, vem da máscara)
    measures: object | None = None

    @cached_property
    def contour(self) -> np.ndarray | None:
        if self.provided_contour is not None:
            return self.provided_contour
        return extract_contour(self.mask)

    def with_mask(self, mask: np.ndarray) -> Sample:
        """Nova amostra com outra máscara; contorno e medidas anteriores deixam de valer."""
        return replace(self, mask=mask, provided_contour=None, measures=None)

    def metrics(self) -> SegmentationMetrics:
        return SegmentationMetrics.from_masks(self.mask, self.reference)


# ----------------------------------------------------------------------------
# Estados do pré-processamento
# ----------------------------------------------------------------------------
def standardize_image(image: np.ndarray, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Reduz a imagem para que o maior lado tenha `size` px, mantendo a proporção."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    dimensions = (max(1, round(width * scale)), max(1, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, dimensions, interpolation=interpolation)


@dataclass(frozen=True)
class Standardize(State[Sample]):
    """Reduz a imagem (e a referência) para que o maior lado tenha `size` px, mantendo a proporção."""

    size: int = SELECTED_PREPROCESSING.size

    @property
    def name(self) -> str:
        return f"Padronizar ({self.size} px)"

    def execute(self, sample: Sample) -> Sample:
        image = standardize_image(sample.image, self.size)
        dimensions = (image.shape[1], image.shape[0])  # (largura, altura), como o OpenCV espera
        return replace(sample, image=image, reference=self._resize_reference(sample.reference, dimensions))

    @staticmethod
    def _resize_reference(reference: np.ndarray | None, dimensions: tuple[int, int]) -> np.ndarray | None:
        if reference is None:
            return None
        resized = cv2.resize(reference, dimensions, interpolation=cv2.INTER_NEAREST)
        return (resized > BINARY_THRESHOLD).astype(np.uint8) * MASK_ON


@dataclass(frozen=True)
class HairAnalysis:
    """Etapas intermediárias da detecção de pelos, na ordem em que são calculadas."""

    gray: np.ndarray
    closing: np.ndarray
    blackhat: np.ndarray
    hair_mask: np.ndarray  # limiar do black-hat, já dilatada


@dataclass(frozen=True)
class RemoveHair(State[Sample]):
    """Detecta pelos (fechamento, black-hat, limiar e dilatação) e os reconstrói por inpainting."""

    config: PreprocessingConfig = SELECTED_PREPROCESSING

    @property
    def name(self) -> str:
        return "Remover pelos"

    def execute(self, sample: Sample) -> Sample:
        hair_mask = self.detect(sample.image)
        hairless = self.inpaint(sample.image, hair_mask)
        return replace(sample, image=hairless, image_with_hair=sample.image, hair_mask=hair_mask)

    def analyze(self, image: np.ndarray) -> HairAnalysis:
        """Cinza, fechamento, black-hat e máscara de pelos (limiar e dilatação) de uma imagem BGR."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        size = (self.config.kernel_size, self.config.kernel_size)
        kernel = cv2.getStructuringElement(self.config.element_shape.value, size)
        closing = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        blackhat = cv2.subtract(closing, gray)
        _, hair = cv2.threshold(blackhat, self.config.threshold, MASK_ON, cv2.THRESH_BINARY)
        dilation = np.ones(HAIR_DILATION_KERNEL, np.uint8)
        return HairAnalysis(gray, closing, blackhat, cv2.dilate(hair, dilation, iterations=HAIR_DILATION_ITERATIONS))

    def detect(self, image: np.ndarray) -> np.ndarray:
        return self.analyze(image).hair_mask

    def inpaint(self, image: np.ndarray, hair_mask: np.ndarray) -> np.ndarray:
        return cv2.inpaint(image, hair_mask, self.config.radius, self.config.method.value)


@dataclass(frozen=True)
class SkipHairRemoval(State[Sample]):
    """Não faz nada com os pelos: é a referência "sem tratamento" dos experimentos (máscara de pelos vazia)."""

    @property
    def name(self) -> str:
        return "Sem tratamento"

    def execute(self, sample: Sample) -> Sample:
        empty = np.zeros(sample.image.shape[:2], np.uint8)
        return replace(sample, image_with_hair=sample.image, hair_mask=empty)


def hair_removal_machine(config: PreprocessingConfig | None) -> StateMachine[Sample]:
    """Só a remoção de pelos (sem padronizar); `None` é a referência sem tratamento."""
    state = SkipHairRemoval() if config is None else RemoveHair(config)
    return StateMachine.linear([state], name="Remoção de pelos")


def preprocessing_machine(config: PreprocessingConfig = SELECTED_PREPROCESSING) -> StateMachine[Sample]:
    return StateMachine.linear([Standardize(config.size), RemoveHair(config)], name="Pré-processamento")


PREPROCESSING = preprocessing_machine()


def preprocess(image_path: str, reference_path: str | None = None) -> Sample:
    """Lê uma imagem (e a referência, se houver) e aplica o pré-processamento da Parte 1."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE) if reference_path else None
    return PREPROCESSING.execute(Sample(image=image, reference=reference))
