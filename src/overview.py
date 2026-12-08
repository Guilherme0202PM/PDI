"""Visão geral do pipeline final: cada etapa, a técnica, os parâmetros, onde está no código e por que foi escolhida.

É a base do notebook `00_visao_geral.ipynb`. A tabela é montada a partir de `FINAL_PIPELINE` (`pipeline.py`), então
acompanha o código: trocar um parâmetro em um `SELECTED_*` muda a tabela sem editar nada aqui. Só o texto das
decisões (`DECISIONS`) é escrito à mão, uma entrada por classe de estado.

    from overview import pipeline_overview, markdown_table
    markdown_table(pipeline_overview())  # uma linha por etapa, com link para a classe
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd

import postprocessing
import preprocessing
import segmentation
from pipeline import FINAL_PIPELINE, PipelineConfig, SkipWhenEmpty
from state_machine import State

ROOT = Path(__file__).resolve().parent.parent  # raiz do repositório (este arquivo fica em src/)
CODE_DIRS = ("src", "tests")
PART_BY_MODULE = {
    "preprocessing": "1. Pré-processamento",
    "segmentation": "2. Segmentação",
    "postprocessing": "3. Pós-processamento",
}
SELECTED_CONSTANTS = (
    (preprocessing, "SELECTED_PREPROCESSING", "remoção de pelos (Parte 1)"),
    (segmentation, "SELECTED_SEGMENTATION", "segmentação escolhida: Otsu (Parte 2)"),
    (segmentation, "SELECTED_REGION_GROWING", "alternativa comparada: crescimento de regiões (Parte 2)"),
    (postprocessing, "SELECTED_CONFIG", "refinamento e suavização do contorno (Parte 3)"),
)


@dataclass(frozen=True)
class Decision:
    technique: str
    alternatives: str
    reason: str
    evidence: str  # link relativo para a seção do README com os números


DECISIONS: dict[type, Decision] = {
    preprocessing.Standardize: Decision(
        "Redimensionamento (`cv2.resize`, `INTER_AREA`) com o maior lado fixo",
        "Resolução original (de 640 x 480 a 6708 x 4439 px)",
        "Um elemento estruturante de tamanho fixo só representa a mesma escala física se as imagens tiverem a mesma "
        "escala; 1024 px preserva a lesão e torna as grades de experimentos viáveis.",
        "readme_parte1.md#42-padronização-da-resolução",
    ),
    preprocessing.RemoveHair: Decision(
        "Fechamento + black-hat (`cv2.morphologyEx`), limiar, dilatação e inpainting (`cv2.inpaint`)",
        "Telea x Navier-Stokes x sem remoção; elemento 5 a 25 px; limiar 5 a 60; raio 1 a 5; retângulo, cruz e elipse",
        "Com pelos sintéticos (referência conhecida), Navier-Stokes teve PSNR e SSIM maiores que Telea; a grade levou "
        "limiar 10 -> 40 e elemento 17 -> 9, que subiu a precisão da máscara de pelos de 14 % para 56 % e o SSIM de "
        "0,875 para 0,984.",
        "readme_parte1.md#65-otimização-conjunta-por-busca-em-grade",
    ),
    segmentation.ExtractChannel: Decision(
        "Um canal de cor (`cv2.cvtColor` para HSV)",
        "10 canais: R, G, B, H, S, V, L*, a*, b* e cinza; B, G e S nos experimentos",
        "S e B têm a menor sobreposição entre os histogramas de lesão e pele (0,48); no Otsu, o S dá Dice 0,794 "
        "contra 0,702 do B e 0,629 do G.",
        "readme_parte2.md#5-espaços-de-cor",
    ),
    segmentation.SmoothChannel: Decision(
        "Filtro gaussiano no canal (`cv2.GaussianBlur`)",
        "Sem filtro; gaussiano σ 1 a 8; mediana 5 a 15",
        "Reduz a variância dentro de cada região e aproxima o histograma de dois modos; é a etapa que mais contribui "
        "no pipeline completo (+0,029 de Dice, p < 0,001).",
        "readme_parte4.md#6-contribuição-de-cada-etapa",
    ),
    segmentation.ExcludeVignette: Decision(
        "Máscara de pixels válidos: regiões escuras ligadas à borda ficam fora do cálculo do limiar",
        "Com x sem exclusão",
        "A moldura escura forma um terceiro modo no histograma e desloca o limiar; o efeito médio é pequeno "
        "(+0,003) porque só afeta as imagens com vinheta.",
        "readme_parte2.md#8-experimentos-e-sensibilidade",
    ),
    segmentation.OtsuThreshold: Decision(
        "Limiar de Otsu (`cv2.threshold`, `THRESH_OTSU`) só nos pixels válidos",
        "Crescimento de regiões (`cv2.floodFill`, semente central, tolerância 12 a 70)",
        "Otsu: Dice 0,794 x 0,722, vence em 69 de 100 imagens (Wilcoxon p = 0,0002); não depende de a semente cair "
        "na lesão (especificidade 0,94 x 0,75).",
        "readme_parte2.md#9-otsu-x-crescimento-de-regiões",
    ),
    postprocessing.Opening: Decision(
        "Abertura morfológica (`cv2.morphologyEx`, `MORPH_OPEN`)",
        "Elemento 3 a 61 px; retângulo, cruz e elipse; com x sem abertura",
        "Remove ilhas pequenas de ruído; o efeito no Dice é quase nulo (< 0,005 entre 3 e 25 px) e a elipse é a "
        "que menos erode lesões finas.",
        "readme_parte3.md#53-sensibilidade-das-operações-morfológicas",
    ),
    postprocessing.Closing: Decision(
        "Fechamento morfológico (`cv2.morphologyEx`, `MORPH_CLOSE`)",
        "Elemento 3 a 61 px; com x sem fechamento",
        "Une fragmentos da lesão (+0,002 de Dice, p < 0,001). O de 61 px ganhou 0,011 na validação, mas deforma a "
        "borda medida na Parte 3 e não foi adotado.",
        "readme_parte4.md#9-limitações-e-próximos-passos",
    ),
    postprocessing.FillHoles: Decision(
        "Preenchimento de buracos (`cv2.floodFill` a partir da moldura)",
        "Com x sem preenchimento",
        "A lesão é uma região simplesmente conexa; buracos internos são falhas do limiar em áreas claras da lesão.",
        "readme_parte3.md#42-refinamento-da-máscara",
    ),
    postprocessing.SelectRegion: Decision(
        "Um único componente conexo (`cv2.connectedComponentsWithStats`), o mais central entre os grandes",
        "Sem seleção, maior componente, central com área mínima de 10 % ou 30 %, central evitando a borda",
        "Central (10 %) teve o maior Dice (0,824 x 0,806 do maior); evitar a borda corrige alguns casos mas derruba "
        "a média para 0,738, porque 13 % das lesões tocam a borda.",
        "readme_parte3.md#55-critério-de-seleção-da-região",
    ),
    postprocessing.FourierDescriptors: Decision(
        "Descritores de Fourier do contorno: passa-baixas que mantém K harmônicos",
        "Gaussiano σ 4 a 32, Fourier K 3 a 15, Douglas-Peucker, mediana na máscara",
        "Com K = 8 remove o serrilhado de pixel mantendo a área (-0,4 % contra -1,6 % do gaussiano σ = 8) e o Dice; "
        "preserva a ordenação da irregularidade entre lesões (ρ = 0,75 na compacidade).",
        "readme_parte3.md#54-suavização-do-contorno",
    ),
}


def unwrap(state: State) -> State:
    """O estado real por trás de `SkipWhenEmpty`, que só protege o pós-processamento contra máscaras vazias."""
    return state.inner if isinstance(state, SkipWhenEmpty) else state


def relative_path(path: str | Path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()


def source_location(obj: object) -> tuple[str, int]:
    """Arquivo (relativo à raiz do repositório) e linha em que uma classe ou função é definida."""
    return relative_path(inspect.getsourcefile(obj)), inspect.getsourcelines(obj)[1]


def constant_location(module: object, name: str) -> tuple[str, int]:
    """Arquivo e linha da atribuição de uma constante de módulo (`NOME = ...`)."""
    path = Path(inspect.getsourcefile(module))
    pattern = re.compile(rf"^{re.escape(name)}\s*[:=]")
    line = next(number for number, text in enumerate(path.read_text().splitlines(), 1) if pattern.match(text))
    return relative_path(path), line


def link(location: tuple[str, int], label: str | None = None) -> str:
    """Link Markdown `arquivo:linha` que abre o arquivo na linha (GitHub, VS Code e JupyterLab)."""
    path, line = location
    return f"[{label or f'{path}:{line}'}]({path}#L{line})"


def format_value(value: object) -> str:
    if isinstance(value, Enum):
        return str(value.value) if isinstance(value.value, str) else value.name.lower()
    return str(value)


def parameter_items(obj: object) -> list[str]:
    items = []
    for field in dataclasses.fields(obj):
        value = getattr(obj, field.name)
        items.extend(parameter_items(value) if dataclasses.is_dataclass(value) else [f"{field.name}={format_value(value)}"])
    return items


def parameters(obj: object) -> str:
    """Os campos de um dataclass como `nome=valor`; os dataclasses aninhados entram já abertos."""
    return ", ".join(parameter_items(obj)) if dataclasses.is_dataclass(obj) else ""


def part_of(state: State) -> str:
    return PART_BY_MODULE.get(type(state).__module__, type(state).__module__)


def pipeline_overview(config: PipelineConfig = FINAL_PIPELINE) -> pd.DataFrame:
    """Uma linha por etapa do pipeline final, na ordem de execução."""
    rows = []
    for state in map(unwrap, config.states()):
        decision = DECISIONS[type(state)]
        rows.append(
            {
                "parte": part_of(state),
                "etapa": state.name,
                "técnica": decision.technique,
                "parâmetros": parameters(state) or "-",
                "código": link(source_location(type(state)), type(state).__name__),
                "alternativas testadas": decision.alternatives,
                "por que": decision.reason,
                "evidência": f"[seção]({decision.evidence})",
            }
        )
    return pd.DataFrame(rows)


def selected_configurations() -> pd.DataFrame:
    """Onde ficam as configurações escolhidas: é nesses objetos que se muda um parâmetro do pipeline."""
    rows = [
        {"constante": link(constant_location(module, name), name), "o que define": description}
        for module, name, description in SELECTED_CONSTANTS
    ]
    final = constant_location(inspect.getmodule(PipelineConfig), "FINAL_PIPELINE")
    rows.append({"constante": link(final, "FINAL_PIPELINE"), "o que define": "pipeline final (junta as três configurações)"})
    return pd.DataFrame(rows)


def module_summary(path: Path) -> str:
    """O primeiro parágrafo da docstring do módulo, numa linha."""
    docstring = ast.get_docstring(ast.parse(path.read_text())) or "-"
    return " ".join(docstring.split("\n\n")[0].split())


def module_map(
    root: Path = ROOT, folders: Iterable[str] = CODE_DIRS, exclude: Iterable[str] = ("animation.py",)
) -> pd.DataFrame:
    """Os módulos Python de `src/` e `tests/` com a primeira linha da docstring."""
    files = [
        path for folder in folders for path in sorted((root / folder).glob("*.py")) if path.name not in set(exclude)
    ]
    return pd.DataFrame(
        [
            {"módulo": f"[{path.name}]({relative_path(path)})", "responsabilidade": module_summary(path)}
            for path in files
        ]
    )


def markdown_table(table: pd.DataFrame) -> str:
    """Tabela Markdown simples; diferente do HTML do pandas, mantém os links clicáveis."""

    def cell(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(map(cell, table.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = ["| " + " | ".join(map(cell, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, rule, *body])
