"""Pares imagem/referência da ISIC 2018 (Task 1) e cache em disco das imagens já processadas.

pairs = load_pairs(images_dir, references_dir)
invalid = validate_pairs(pairs)
cache = PreprocessedCache(Path("dados/cache"))
cache.populate("validacao", pairs, produce, versions)
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_PATTERN = "ISIC_*.jpg"
REFERENCE_SUFFIX = "_segmentation.png"
BINARY_VALUES = [0, 255]
CACHE_EXTENSION = ".png"

Progress = Callable[[Iterable], Iterable]  # por exemplo, `tqdm`


def track(items: Iterable, progress: Progress | None) -> Iterable:
    """Os mesmos itens, envolvidos pela barra de progresso quando houver uma."""
    return items if progress is None else progress(items)


class Column:
    """Colunas da tabela de pares (nomes em português, como nos demais resultados)."""

    ID, IMAGE, MASK, SUBSET = "id", "imagem", "mascara", "conjunto"
    ALL = (ID, IMAGE, MASK)


@dataclass(frozen=True)
class Subset:
    """Um conjunto da ISIC (validação, treinamento ou teste) e se ele deve ser usado."""

    name: str
    images_folder: str
    references_folder: str
    enabled: bool = True


class Version(Enum):
    """Versões de uma imagem guardadas no cache; o valor é o sufixo do arquivo."""

    STANDARDIZED = "padronizada"
    HAIRLESS = "sem_pelos"
    HAIR_MASK = "mascara_pelos"
    REFERENCE = "gt"
    RAW_MASK = "otsu"

    @property
    def is_color(self) -> bool:
        return self in (Version.STANDARDIZED, Version.HAIRLESS)


def load_pairs(images_dir: Path | str, references_dir: Path | str) -> pd.DataFrame:
    """Associa `ISIC_X.jpg` a `ISIC_X_segmentation.png` pelo identificador."""
    images_dir, references_dir = Path(images_dir), Path(references_dir)
    rows = [_pair_row(image, references_dir) for image in sorted(images_dir.rglob(IMAGE_PATTERN))]
    return pd.DataFrame([row for row in rows if row], columns=list(Column.ALL))


def _pair_row(image: Path, references_dir: Path) -> dict | None:
    reference = next(references_dir.rglob(image.stem + REFERENCE_SUFFIX), None)
    if reference is None:
        return None
    return {Column.ID: image.stem, Column.IMAGE: str(image), Column.MASK: str(reference)}


def is_valid_pair(image_path: str, reference_path: str) -> bool:
    """Lê as duas, confere que têm o mesmo tamanho e que a referência é binária (0/255)."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    reference = cv2.imread(reference_path, cv2.IMREAD_GRAYSCALE)
    if image is None or reference is None:
        return False
    return image.shape[:2] == reference.shape and bool(np.isin(reference, BINARY_VALUES).all())


def validate_pairs(pairs: pd.DataFrame, progress: Progress | None = None) -> list[str]:
    """Identificadores dos pares com problema (ilegível, tamanhos diferentes ou referência não binária)."""
    rows = track(pairs.iterrows(), progress)
    return [row[Column.ID] for _, row in rows if not is_valid_pair(row[Column.IMAGE], row[Column.MASK])]


class PreprocessedCache:
    """Imagens já processadas, em `<raiz>/<conjunto>/<id>_<versão>.png`."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    def path(self, subset: str, image_id: str, version: Version) -> Path:
        return self.root / subset / f"{image_id}_{version.value}{CACHE_EXTENSION}"

    def has(self, subset: str, image_id: str, versions: Sequence[Version]) -> bool:
        return all(self.path(subset, image_id, version).exists() for version in versions)

    def read(self, subset: str, image_id: str, version: Version) -> np.ndarray:
        mode = cv2.IMREAD_COLOR if version.is_color else cv2.IMREAD_GRAYSCALE
        return cv2.imread(str(self.path(subset, image_id, version)), mode)

    def write(self, subset: str, image_id: str, version: Version, array: np.ndarray) -> None:
        destination = self.path(subset, image_id, version)
        destination.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(destination), array)

    def missing(self, subset: str, pairs: pd.DataFrame, versions: Sequence[Version]) -> list[pd.Series]:
        """Linhas de `pairs` que ainda não têm todas as versões no cache."""
        return [row for _, row in pairs.iterrows() if not self.has(subset, row[Column.ID], versions)]

    def populate(
        self,
        subset: str,
        pairs: pd.DataFrame,
        produce: Callable[[pd.Series], dict[Version, np.ndarray]],
        versions: Sequence[Version],
        progress: Progress | None = None,
    ) -> int:
        """Gera e grava as versões que faltam; devolve quantas imagens foram processadas."""
        missing = self.missing(subset, pairs, versions)
        for row in track(missing, progress):
            produced = produce(row)
            for version in versions:
                self.write(subset, row[Column.ID], version, produced[version])
        return len(missing)
