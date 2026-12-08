"""Parte 2: segmentação da lesão por cor (Otsu) e por crescimento de regiões, como estados da máquina.

Cada configuração (`SegmentationConfig`) monta uma máquina linear sobre a mesma `Sample` do pré-processamento:

    ExtractChannel -> SmoothChannel -> [ExcludeVignette] -> OtsuThreshold | GrowRegion

    config = SegmentationConfig.otsu(Channel.S, Smoothing(SmoothingKind.GAUSSIAN, 8))
    sample = config.machine().execute(preprocess(image_path))
    sample.mask, sample.threshold
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from preprocessing import MASK_ON, SELECTED_PREPROCESSING, PreprocessingConfig, Sample
from state_machine import State, StateMachine

CONNECTIVITY = 8  # vizinhança do crescimento de regiões
VIGNETTE_THRESHOLD = 20  # nível de cinza até o qual o canto escuro conta como vinheta
VIGNETTE_DILATION = 15  # raio (px) da dilatação aplicada à vinheta
MIN_VALID_FRACTION = 0.05  # abaixo disso, a exclusão da vinheta é ignorada
FLOOD_BARRIER = 1  # valor que marca pixels inválidos na máscara do floodFill
FLOOD_MARGIN = 2  # o floodFill exige uma máscara 2 px maior que a imagem


class Channel(Enum):
    """Canais de cor analisados; `label` é o nome usado nas tabelas e gráficos."""

    R = "R"
    G = "G"
    B = "B"
    H = "H"
    S = "S"
    V = "V"
    L = "L*"
    A = "a*"
    B_LAB = "b*"
    GRAY = "Cinza"

    @property
    def label(self) -> str:
        return self.value


CHANNEL_SPACES = {
    Channel.R: "RGB",
    Channel.G: "RGB",
    Channel.B: "RGB",
    Channel.H: "HSV",
    Channel.S: "HSV",
    Channel.V: "HSV",
    Channel.L: "CIELAB",
    Channel.A: "CIELAB",
    Channel.B_LAB: "CIELAB",
    Channel.GRAY: "Cinza",
}


class Polarity(Enum):
    """Em que lado do limiar fica a lesão no canal."""

    DARK = "escura"
    LIGHT = "clara"


CHANNEL_POLARITY = {Channel.B: Polarity.DARK, Channel.G: Polarity.DARK, Channel.S: Polarity.LIGHT}


class SmoothingKind(Enum):
    GAUSSIAN = "gaussiano"
    MEDIAN = "mediana"


class Method(Enum):
    OTSU = "otsu"
    REGION_GROWING = "crescimento"


@dataclass(frozen=True)
class Smoothing:
    kind: SmoothingKind
    param: float  # σ do gaussiano ou lado (ímpar) do kernel da mediana

    def apply(self, channel: np.ndarray) -> np.ndarray:
        if self.kind is SmoothingKind.GAUSSIAN:
            return cv2.GaussianBlur(channel, (0, 0), self.param)
        return cv2.medianBlur(channel, int(self.param))


def extract_channels(image_bgr: np.ndarray) -> dict[Channel, np.ndarray]:
    """Os 10 canais de cor (RGB, HSV, CIELAB e cinza) de uma imagem BGR."""
    b, g, r = cv2.split(image_bgr)
    h, s, v = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV))
    lightness, a, b_lab = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB))
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return {
        Channel.R: r, Channel.G: g, Channel.B: b, Channel.H: h, Channel.S: s, Channel.V: v,
        Channel.L: lightness, Channel.A: a, Channel.B_LAB: b_lab, Channel.GRAY: gray,
    }  # fmt: skip


# (conversão de cor, índice do canal na imagem convertida); None = sem conversão / imagem de um canal só
CHANNEL_SOURCE = {
    Channel.R: (None, 2), Channel.G: (None, 1), Channel.B: (None, 0),
    Channel.H: (cv2.COLOR_BGR2HSV, 0), Channel.S: (cv2.COLOR_BGR2HSV, 1), Channel.V: (cv2.COLOR_BGR2HSV, 2),
    Channel.L: (cv2.COLOR_BGR2LAB, 0), Channel.A: (cv2.COLOR_BGR2LAB, 1), Channel.B_LAB: (cv2.COLOR_BGR2LAB, 2),
    Channel.GRAY: (cv2.COLOR_BGR2GRAY, None),
}  # fmt: skip


def extract_channel(image_bgr: np.ndarray, channel: Channel) -> np.ndarray:
    """Um único canal (converte a imagem só quando o canal pede); mais barato que `extract_channels`."""
    conversion, index = CHANNEL_SOURCE[channel]
    converted = image_bgr if conversion is None else cv2.cvtColor(image_bgr, conversion)
    return converted if index is None else np.ascontiguousarray(converted[:, :, index])


def vignette_mask(image_bgr: np.ndarray, threshold: int = VIGNETTE_THRESHOLD, dilation: int = VIGNETTE_DILATION):
    """Região escura ligada à borda da imagem (efeito do dermatoscópio), levemente dilatada."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, labels = cv2.connectedComponents((gray <= threshold).astype(np.uint8))
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    vignette = np.isin(labels, border[border != 0]).astype(np.uint8) * MASK_ON
    if dilation <= 0:
        return vignette
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation + 1,) * 2)
    return cv2.dilate(vignette, element)


# ----------------------------------------------------------------------------
# Estados
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ExtractChannel(State[Sample]):
    channel: Channel

    @property
    def name(self) -> str:
        return f"Extrair canal {self.channel.label}"

    def execute(self, sample: Sample) -> Sample:
        valid = np.ones(sample.image.shape[:2], bool)
        return replace(sample, channel=extract_channel(sample.image, self.channel), valid=valid)


@dataclass(frozen=True)
class SmoothChannel(State[Sample]):
    smoothing: Smoothing

    @property
    def name(self) -> str:
        return f"Suavizar ({self.smoothing.kind.value} {self.smoothing.param:g})"

    def execute(self, sample: Sample) -> Sample:
        return replace(sample, channel=self.smoothing.apply(sample.channel))


@dataclass(frozen=True)
class ExcludeVignette(State[Sample]):
    """Marca a vinheta como inválida; se sobrar pouco da imagem, ignora a exclusão."""

    @property
    def name(self) -> str:
        return "Excluir vinheta"

    def execute(self, sample: Sample) -> Sample:
        valid = vignette_mask(sample.image) == 0
        if valid.mean() < MIN_VALID_FRACTION:
            valid[:] = True
        return replace(sample, valid=valid)


@dataclass(frozen=True)
class OtsuThreshold(State[Sample]):
    """Limiar de Otsu calculado só com os pixels válidos; a polaridade vem do canal."""

    polarity: Polarity

    @property
    def name(self) -> str:
        return "Otsu"

    def execute(self, sample: Sample) -> Sample:
        pixels = sample.channel[sample.valid].reshape(-1, 1)
        threshold, _ = cv2.threshold(pixels, 0, MASK_ON, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kind = cv2.THRESH_BINARY_INV if self.polarity is Polarity.DARK else cv2.THRESH_BINARY
        _, mask = cv2.threshold(sample.channel, threshold, MASK_ON, kind)
        mask[~sample.valid] = 0
        return replace(sample, mask=mask, threshold=int(threshold))


@dataclass(frozen=True)
class GrowRegion(State[Sample]):
    """Crescimento de regiões a partir da semente no centro: |f(p) - f(semente)| <= tolerância."""

    tolerance: int

    @property
    def name(self) -> str:
        return f"Crescimento de regiões (tol={self.tolerance})"

    def execute(self, sample: Sample) -> Sample:
        height, width = sample.channel.shape
        seed = (width // 2, height // 2)  # OpenCV usa (coluna, linha)
        barrier = np.zeros((height + FLOOD_MARGIN, width + FLOOD_MARGIN), np.uint8)
        barrier[1:-1, 1:-1][~sample.valid] = FLOOD_BARRIER
        # FIXED_RANGE compara cada pixel com a semente (e não com o vizinho já anexado); o resultado
        # é escrito só na máscara, com valor MASK_ON
        flags = CONNECTIVITY | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (MASK_ON << 8)
        cv2.floodFill(sample.channel.copy(), barrier, seed, 0, self.tolerance, self.tolerance, flags)
        mask = (barrier[1:-1, 1:-1] == MASK_ON).astype(np.uint8) * MASK_ON
        return replace(sample, mask=mask, seed=seed, seed_value=int(sample.channel[seed[1], seed[0]]))


# ----------------------------------------------------------------------------
# Configuração
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class SegmentationConfig:
    method: Method
    channel: Channel
    smoothing: Smoothing | None = None
    remove_vignette: bool = False
    tolerance: int | None = None  # só no crescimento de regiões

    @classmethod
    def otsu(cls, channel: Channel, smoothing: Smoothing | None = None, remove_vignette: bool = True):
        return cls(Method.OTSU, channel, smoothing, remove_vignette)

    @classmethod
    def region_growing(
        cls, channel: Channel, tolerance: int, smoothing: Smoothing | None = None, remove_vignette: bool = False
    ):
        return cls(Method.REGION_GROWING, channel, smoothing, remove_vignette, tolerance)

    def states(self) -> list[State[Sample]]:
        states = [ExtractChannel(self.channel)]
        if self.smoothing is not None:
            states.append(SmoothChannel(self.smoothing))
        if self.remove_vignette:
            states.append(ExcludeVignette())
        return [*states, self._final_state()]

    def _final_state(self) -> State[Sample]:
        if self.method is Method.OTSU:
            return OtsuThreshold(CHANNEL_POLARITY[self.channel])
        return GrowRegion(self.tolerance)

    def machine(self) -> StateMachine[Sample]:
        return StateMachine.linear(self.states(), name=f"Segmentação {self.method.value} ({self.channel.label})")

    def describe(self) -> dict:
        """Colunas que identificam a configuração nas tabelas de resultado (nomes em português)."""
        smoothing = self.smoothing
        return {
            "metodo": self.method.value,
            "filtro": smoothing.kind.value if smoothing else "nenhum",
            "param": smoothing.param if smoothing else 0,
            "vinheta": self.remove_vignette,
            "tolerancia": self.tolerance or 0,  # 0 no Otsu
        }

    @classmethod
    def from_json_dict(cls, method: str, data: dict) -> SegmentationConfig:
        """Lê uma entrada de `configuracao_final.json` (`method` é a chave: "otsu" ou "crescimento")."""
        raw = data.get("suavizacao")
        smoothing = Smoothing(SmoothingKind(raw["filtro"]), raw["param"]) if raw else None
        return cls(
            method=Method(method),
            channel=Channel(data["canal"]),
            smoothing=smoothing,
            remove_vignette=data["remover_vinheta"],
            tolerance=data.get("tolerancia"),
        )

    def to_json_dict(self) -> dict:
        data = {"canal": self.channel.value, "remover_vinheta": self.remove_vignette}
        if self.smoothing:
            data["suavizacao"] = {"filtro": self.smoothing.kind.value, "param": self.smoothing.param}
        if self.tolerance is not None:
            data["tolerancia"] = self.tolerance
        return data


# Configurações finais da Parte 2 (configuracao_final.json)
SELECTED_SEGMENTATION = SegmentationConfig.otsu(Channel.S, Smoothing(SmoothingKind.GAUSSIAN, 8), remove_vignette=True)
SELECTED_REGION_GROWING = SegmentationConfig.region_growing(
    Channel.B, 48, Smoothing(SmoothingKind.GAUSSIAN, 8), remove_vignette=False
)

CANDIDATE_CHANNELS = (Channel.B, Channel.G, Channel.S)  # canais escolhidos pelo estudo de histogramas


def _configs_for(
    smoothing: Smoothing | None, vignette: bool, tolerances: Sequence[int], channels: Sequence[Channel]
) -> list[SegmentationConfig]:
    otsu = [SegmentationConfig.otsu(channel, smoothing, vignette) for channel in channels]
    growing = [
        SegmentationConfig.region_growing(channel, tolerance, smoothing, vignette)
        for tolerance in tolerances
        for channel in channels
    ]
    return [*otsu, *growing]


def config_grid(
    smoothings: Sequence[Smoothing | None],
    vignettes: Sequence[bool],
    tolerances: Sequence[int],
    channels: Sequence[Channel] = CANDIDATE_CHANNELS,
) -> list[SegmentationConfig]:
    """Todas as combinações, na ordem: suavização -> vinheta -> método (Otsu e, depois, cada tolerância) -> canal."""
    pairs = product(smoothings, vignettes)
    return [
        config for smoothing, vignette in pairs for config in _configs_for(smoothing, vignette, tolerances, channels)
    ]


@dataclass(frozen=True)
class FinalConfiguration:
    """O que a Parte 2 entrega: pré-processamento, método escolhido e a configuração de cada método."""

    preprocessing: PreprocessingConfig
    final_method: Method
    otsu: SegmentationConfig
    region_growing: SegmentationConfig

    @property
    def final(self) -> SegmentationConfig:
        return self.otsu if self.final_method is Method.OTSU else self.region_growing

    def to_json_dict(self) -> dict:
        return {
            "preprocessamento": self.preprocessing.to_json_dict(),
            "metodo_final": self.final_method.value,
            Method.OTSU.value: self.otsu.to_json_dict(),
            Method.REGION_GROWING.value: self.region_growing.to_json_dict(),
        }

    @classmethod
    def from_json_dict(cls, data: dict) -> FinalConfiguration:
        return cls(
            preprocessing=PreprocessingConfig.from_json_dict(data["preprocessamento"]),
            final_method=Method(data["metodo_final"]),
            otsu=SegmentationConfig.from_json_dict(Method.OTSU.value, data[Method.OTSU.value]),
            region_growing=SegmentationConfig.from_json_dict(
                Method.REGION_GROWING.value, data[Method.REGION_GROWING.value]
            ),
        )

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_json_dict(), indent=4, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> FinalConfiguration:
        return cls.from_json_dict(json.loads(Path(path).read_text(encoding="utf-8")))


FINAL_CONFIGURATION = FinalConfiguration(
    SELECTED_PREPROCESSING, Method.OTSU, SELECTED_SEGMENTATION, SELECTED_REGION_GROWING
)
