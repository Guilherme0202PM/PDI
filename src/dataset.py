"""Pares imagem/referência da ISIC 2018 (Task 1), fontes dos arquivos e cache das imagens já processadas.

source = LocalSource(Path("dados"))                # ou DriveSource(...) no Colab
pairs = load_valid_pairs(source, isic_subsets())   # conjuntos ativos, validados
cache = PreprocessedCache(Path("dados/cache"))
cache.populate("validacao", pairs, produce, versions)
"""

from __future__ import annotations

import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import cached_property, partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

IMAGE_PATTERN = "ISIC_*.jpg"
REFERENCE_SUFFIX = "_segmentation.png"
BINARY_VALUES = [0, 255]
CACHE_EXTENSION = ".png"

ZIP_SUFFIX = ".zip"
REPORT_NAME_WIDTH = 12
DRIVE_PAGE_SIZE = 100  # arquivos listados por consulta
DRIVE_CHUNK = 32 * 1024 * 1024  # bytes baixados por vez
BYTES_PER_MB = 1024**2

Progress = Callable[[Iterable], Iterable]  # por exemplo, `tqdm`
Log = Callable[[str], None]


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


def isic_subsets(validation: bool = True, training: bool = False, test: bool = False) -> list[Subset]:
    """Os três conjuntos da ISIC 2018 Task 1; o treinamento (~10 GB) e o teste vêm desligados por padrão."""
    return [
        Subset("validacao", "ISIC2018_Task1-2_Validation_Input", "ISIC2018_Task1_Validation_GroundTruth", validation),
        Subset("treinamento", "ISIC2018_Task1-2_Training_Input", "ISIC2018_Task1_Training_GroundTruth", training),
        Subset("teste", "ISIC2018_Task1-2_Test_Input", "ISIC2018_Task1_Test_GroundTruth", test),
    ]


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


def load_pairs(images_dir: Path | str, references_dir: Path | str, log: Log | None = None) -> pd.DataFrame:
    """Associa `ISIC_X.jpg` a `ISIC_X_segmentation.png` pelo identificador; `log` recebe o relatório da contagem."""
    images = sorted(Path(images_dir).rglob(IMAGE_PATTERN))
    references = {path.name: path for path in Path(references_dir).rglob("*" + REFERENCE_SUFFIX)}
    rows = filter(None, (_pair_row(image, references) for image in images))
    pairs = pd.DataFrame(list(rows), columns=list(Column.ALL))
    _report_pairs(log or _discard, len(images), len(references), len(pairs))
    return pairs


def _discard(message: str) -> None:
    """Destino padrão do relatório: não mostra nada."""


def _pair_row(image: Path, references: dict[str, Path]) -> dict | None:
    reference = references.get(image.stem + REFERENCE_SUFFIX)
    if reference is None:
        return None
    return {Column.ID: image.stem, Column.IMAGE: str(image), Column.MASK: str(reference)}


def _report_pairs(log: Log, n_images: int, n_references: int, n_pairs: int) -> None:
    log(f"Total de imagens: {n_images}")
    log(f"Total de máscaras: {n_references}")
    log(f"Pares encontrados: {n_pairs}")
    log(f"Imagens sem máscara: {n_images - n_pairs}")


class Inspection:
    """Colunas do relatório de `inspect_pairs` (nomes em português, como nos demais resultados)."""

    IMAGE_OK, REFERENCE_OK, SAME_SIZE, BINARY = "imagem_valida", "mascara_valida", "mesmas_dimensoes", "mascara_binaria"
    HEIGHT, WIDTH, VALID = "altura", "largura", "valido"


def _same_size(image: np.ndarray | None, reference: np.ndarray | None) -> bool:
    return image is not None and reference is not None and image.shape[:2] == reference.shape


def _is_binary(reference: np.ndarray | None) -> bool:
    return reference is not None and bool(np.isin(reference, BINARY_VALUES).all())


def _inspect_row(row: pd.Series) -> dict:
    image = cv2.imread(row[Column.IMAGE], cv2.IMREAD_COLOR)
    reference = cv2.imread(row[Column.MASK], cv2.IMREAD_GRAYSCALE)
    same_size, binary = _same_size(image, reference), _is_binary(reference)
    height, width = (None, None) if image is None else image.shape[:2]
    return {
        Column.ID: row[Column.ID],
        Inspection.IMAGE_OK: image is not None,
        Inspection.REFERENCE_OK: reference is not None,
        Inspection.SAME_SIZE: same_size,
        Inspection.BINARY: binary,
        Inspection.HEIGHT: height,
        Inspection.WIDTH: width,
        Inspection.VALID: image is not None and same_size and binary,
    }


def inspect_pairs(pairs: pd.DataFrame, progress: Progress | None = None) -> pd.DataFrame:
    """Relatório por par: leitura, dimensões iguais, referência binária (0/255), altura e largura."""
    rows = track(pairs.iterrows(), progress)
    return pd.DataFrame([_inspect_row(row) for _, row in rows])


def validate_pairs(pairs: pd.DataFrame, progress: Progress | None = None) -> list[str]:
    """Identificadores dos pares com problema (ilegível, tamanhos diferentes ou referência não binária)."""
    report = inspect_pairs(pairs, progress)
    return report.loc[~report[Inspection.VALID].astype(bool), Column.ID].tolist()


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


# ----------------------------------------------------------------------------
# Fontes dos arquivos (ZIPs da ISIC)
# ----------------------------------------------------------------------------
class ZipSource(ABC):
    """Entrega a pasta extraída de um ZIP da ISIC, baixando e extraindo só se ainda não existir."""

    delete_archive = False  # apaga o ZIP depois de extrair (só para os baixados)

    def __init__(self, root: Path | str, log: Log = print):
        self.root, self.log = Path(root), log
        self.root.mkdir(parents=True, exist_ok=True)

    def prepare(self, zip_name: str) -> Path:
        folder = self.root / Path(zip_name).stem
        if folder.exists() and any(folder.iterdir()):
            self.log(f"Já disponível: {folder.name}")
            return folder
        archive = self.fetch(zip_name)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(self.root)
        if self.delete_archive:
            archive.unlink()
        self.log(f"Concluído: {zip_name}")
        return folder

    @abstractmethod
    def fetch(self, zip_name: str) -> Path:
        """Garante o ZIP em disco e devolve o caminho dele."""


class LocalSource(ZipSource):
    """Arquivos já presentes na máquina: a pasta extraída ou o ZIP dentro de `root`."""

    def fetch(self, zip_name: str) -> Path:
        archive = self.root / zip_name
        if not archive.exists():
            raise FileNotFoundError(f"{archive} (nem a pasta extraída, nem o ZIP)")
        return archive


class DriveSource(ZipSource):
    """ZIPs de uma pasta do Google Drive.

    O acesso à API entra por duas funções, para o código não depender do Colab:
    `list_files() -> [{"id", "name", ...}]` e `download(file_id, destination)`.
    """

    delete_archive = True

    def __init__(
        self,
        root: Path | str,
        list_files: Callable[[], list[dict]],
        download: Callable[[str, Path], None],
        log: Log = print,
    ):
        super().__init__(root, log)
        self._list_files, self._download = list_files, download

    @cached_property
    def files(self) -> dict[str, dict]:
        return {file["name"]: file for file in self._list_files()}

    def fetch(self, zip_name: str) -> Path:
        if zip_name not in self.files:
            raise FileNotFoundError(zip_name)
        destination = self.root / zip_name
        self._download(self.files[zip_name]["id"], destination)
        return destination


def prepare_subset(source: ZipSource, subset: Subset) -> tuple[Path, Path]:
    """Pastas (imagens, referências) de um conjunto, já extraídas."""
    return (
        source.prepare(subset.images_folder + ZIP_SUFFIX),
        source.prepare(subset.references_folder + ZIP_SUFFIX),
    )


def prepare_enabled(source: ZipSource, subsets: Sequence[Subset]) -> dict[str, tuple[Path, Path]]:
    """Baixa/extrai só os conjuntos ativos; devolve (pasta de imagens, pasta de referências) de cada um."""
    return {subset.name: prepare_subset(source, subset) for subset in subsets if subset.enabled}


def load_valid_pairs(
    source: ZipSource, subsets: Sequence[Subset], progress: Progress | None = None, log: Log = print
) -> pd.DataFrame:
    """Pares válidos dos conjuntos ativos, com a coluna `conjunto`; os inválidos são descartados e contados."""
    tables = [_valid_pairs_of(source, subset, progress, log) for subset in subsets if subset.enabled]
    return pd.concat(tables, ignore_index=True)


def _valid_pairs_of(source: ZipSource, subset: Subset, progress: Progress | None, log: Log) -> pd.DataFrame:
    images_dir, references_dir = prepare_subset(source, subset)
    pairs = load_pairs(images_dir, references_dir)
    invalid = validate_pairs(pairs, progress)
    valid = pairs[~pairs[Column.ID].isin(invalid)].reset_index(drop=True)
    log(f"{subset.name:{REPORT_NAME_WIDTH}s}: {len(valid)} pares válidos | {len(invalid)} descartados")
    return valid.assign(**{Column.SUBSET: subset.name})


# ----------------------------------------------------------------------------
# Google Drive no Colab (as bibliotecas do Google só são importadas quando usadas)
# ----------------------------------------------------------------------------
def _drive_service():
    import google.auth
    from google.colab import auth
    from googleapiclient.discovery import build

    auth.authenticate_user()
    credentials, _ = google.auth.default()
    return build("drive", "v3", credentials=credentials)


def _list_drive_files(service, folder_id: str, log: Log) -> list[dict]:
    query = f"'{folder_id}' in parents and trashed = false"
    request = service.files().list(q=query, fields="files(id, name, size)", pageSize=DRIVE_PAGE_SIZE)
    files = request.execute().get("files", [])
    for file in files:
        log(f"{int(file.get('size', 0)) / BYTES_PER_MB:10.2f} MB | {file['name']}")
    log(f"\nTotal de arquivos: {len(files)}")
    return files


def _download_drive_file(service, file_id: str, destination: Path) -> None:
    from googleapiclient.http import MediaIoBaseDownload

    request = service.files().get_media(fileId=file_id)
    with open(destination, "wb") as output:
        downloader = MediaIoBaseDownload(output, request, chunksize=DRIVE_CHUNK)
        done = False
        while not done:
            status, done = downloader.next_chunk(num_retries=3)
            print(f"Transferindo {destination.name}: {status.progress():.1%}", end="\r")


def colab_drive_source(folder_id: str, root: Path | str, log: Log = print) -> DriveSource:
    """`DriveSource` real para o Colab: autentica no Google e lê os ZIPs da pasta compartilhada."""
    service = _drive_service()
    log("Google Drive conectado!")
    return DriveSource(
        root, partial(_list_drive_files, service, folder_id, log), partial(_download_drive_file, service), log
    )
