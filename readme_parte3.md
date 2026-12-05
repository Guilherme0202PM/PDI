# Segmentação de lesões de pele — Parte 3: Pós-processamento, contorno e caracterização

## Sumário

- [1. Objetivos](#1-objetivos)
- [2. Entrada e integração com as Partes 1 e 2](#2-entrada-e-integração-com-as-partes-1-e-2)
- [3. Ambiente e execução](#3-ambiente-e-execução)
- [4. Metodologia](#4-metodologia)
- [5. Experimentos e resultados](#5-experimentos-e-resultados)
- [6. Configuração selecionada](#6-configuração-selecionada)
- [7. Análise de falhas](#7-análise-de-falhas)
- [8. Limitações](#8-limitações)
- [9. Organização dos arquivos](#9-organização-dos-arquivos)
- [10. Para a Parte 4](#10-para-a-parte-4)
- [11. Padrão de código e migração das Partes 1 e 2](#11-padrão-de-código-e-migração-das-partes-1-e-2)
- [12. Referências](#12-referências)

## 1. Objetivos

Refinar a máscara binária produzida pela segmentação, extrair e suavizar o contorno da lesão e quantificar sua assimetria e a irregularidade da borda, preservando as características reais da lesão.

- Operações morfológicas de abertura e fechamento.
- Preenchimento de buracos e remoção de regiões indesejadas.
- Extração do contorno e comparação de técnicas de suavização.
- Medidas matemáticas de assimetria e de irregularidade da borda.
- Comparação com e sem pós-processamento, análise de sensibilidade dos parâmetros e análise de falhas.

O código usa funções vetorizadas do NumPy e do OpenCV. Os únicos laços são os que percorrem imagens ou combinações de parâmetros nos experimentos. O fluxo é organizado como uma **máquina de estados** (seção 4.1), com um motor genérico que pode ser reaproveitado pelas outras etapas.

## 2. Entrada e integração com as Partes 1 e 2

A entrada é a máscara do **Otsu no canal S** (decisão da Parte 2), calculada sobre a imagem sem pelos (Parte 1), com a configuração final do `pipeline.ipynb`. Os módulos `preprocessing.py` e `segmentation.py` reproduzem essas duas etapas (a equivalência com o código dos notebooks foi conferida; ver seção 11).

| Conjunto | Imagens | Uso nesta etapa |
| --- | ---: | --- |
| Validação | 100 | Todos os experimentos e a escolha dos parâmetros |

Dice médio da máscara bruta nas 100 imagens: **0,7936**. É o valor do Otsu no canal S com gaussiano σ = 8 e sem a vinheta, o mesmo que consta em `bateria_ranking.csv` da Parte 2; o `otsu_por_imagem.csv` traz 0,7860 porque foi gerado com σ = 4.

## 3. Ambiente e execução

Download mínimo (somente a validação, 240 MB): `ISIC2018_Task1-2_Validation_Input.zip` e `ISIC2018_Task1_Validation_GroundTruth.zip`, da pasta compartilhada do Drive. Descompactar em `dados/`.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
unzip ISIC2018_Task1-2_Validation_Input.zip -d dados
unzip ISIC2018_Task1_Validation_GroundTruth.zip -d dados

.venv/bin/python tests.py                           # testes dos módulos (motor, avaliação, pré-processamento...)
```

Abra o `03_posprocessamento.ipynb` no Jupyter ou no VS Code (kernel do `.venv`), ou execute-o com `nbclient`. Ele faz tudo: gera (e guarda em `dados/cache/`) as máscaras de entrada com os módulos das Partes 1 e 2, mostra o passo a passo em uma imagem, executa os experimentos e apresenta os resultados. Com `RERUN_EXPERIMENTS = False` (padrão) ele reaproveita os CSVs de `resultados_posprocessamento/` e só refaz as figuras; com `True` recalcula tudo (cerca de 7 minutos).

Experimentos: `PostProcessingComparison` (com × sem pós-processamento), `StageContribution`, `MorphologySensitivity`, `SmoothingSensitivity`, `RegionCriterionStudy` e `FailureAnalysis`.

## 4. Metodologia

```text
máscara bruta (Otsu)
  → abertura e fechamento (cv2.morphologyEx)
  → preenchimento de buracos (cv2.floodFill do fundo)
  → seleção de uma região (cv2.connectedComponentsWithStats)
  → contorno (cv2.findContours) → reamostragem em 512 pontos
  → suavização → medidas de assimetria e de irregularidade
```

### 4.1. Máquina de estados

O fluxo é uma máquina de estados finita. O motor (`state_machine.py`) é genérico: não conhece imagens, só um contexto que passa de estado em estado. O contexto é o mesmo em todo o pipeline, a `Sample` (`preprocessing.py`): imagem, referência, máscara, contorno e medidas, imutável; cada estado devolve uma nova `Sample` e preenche só o que lhe cabe.

- **Estado:** classe com `execute(context) -> context`. As etapas de refinamento (`Opening`, `Closing`, `FillHoles`, `SelectRegion`), os suavizadores e o cálculo de medidas (`Measure`) são estados.
- **Transição:** de um estado a outro, com guarda opcional. A primeira guarda verdadeira dispara.
- **Máquina linear:** `StateMachine.linear([...])` encadeia os estados na **ordem da lista**; testar `fechamento → abertura` é só inverter a lista.
- **Composição:** uma máquina também é um estado, então o refinamento (uma máquina) entra como um estado do fluxo completo.
- **Trilha:** `steps()` devolve cada estado executado com o contexto resultante; é o que o notebook usa para mostrar o passo a passo.
- **Validação e documentação:** `validate()` acusa estados inalcançáveis, becos sem saída e transições sombreadas; `to_mermaid()` gera os diagramas abaixo.

```python
refinement = StateMachine.linear([Opening(9), Closing(9), FillHoles(), SelectRegion(CentralCriterion())])
for step in refinement.steps(Sample(mask=raw_mask)):
    print(step.name, step.context.mask.sum())
```

Fluxo completo e refinamento (`SELECTED_CONFIG.workflow()` e `.refinement()`):

```mermaid
stateDiagram-v2
    state "Refinamento" as e0
    state "Fourier (K=8)" as e1
    state "Medir" as e2
    [*] --> e0
    e0 --> e1
    e1 --> e2
    e2 --> [*]
```

```mermaid
stateDiagram-v2
    state "Abertura elipse 9x9" as e0
    state "Fechamento elipse 9x9" as e1
    state "Preencher buracos" as e2
    state "Selecionar região (central)" as e3
    [*] --> e0
    e0 --> e1
    e1 --> e2
    e2 --> e3
    e3 --> [*]
```

Cada experimento também é uma máquina de estados, e o `--replotar` é uma transição com guarda que pula a execução e lê os CSVs já salvos:

```mermaid
stateDiagram-v2
    state "PREPARAR" as e0
    state "CARREGAR" as e1
    state "EXECUTAR" as e2
    state "AGREGAR" as e3
    state "SALVAR" as e4
    state "PLOTAR" as e5
    [*] --> e0
    e0 --> e1 : replot_only
    e0 --> e2
    e1 --> e5
    e2 --> e3
    e3 --> e4
    e4 --> e5
    e5 --> [*]
```

### 4.2. Refinamento da máscara

- **Abertura e fechamento:** elemento estruturante (`ElementShape.ELLIPSE`, `RECTANGLE` ou `CROSS`) de tamanho ímpar, aplicados na ordem em que aparecem na lista de etapas.
- **Preenchimento de buracos:** `floodFill` a partir de um canto de uma moldura de 1 px; o que o fundo não alcança é buraco e é unido à máscara.
- **Seleção de região:** mantém um único componente conexo. Critério `maior` (maior área) ou `central`: entre os componentes com área ≥ 10 % da maior, o de centroide mais próximo do centro da imagem.

### 4.3. Contorno e suavização

O contorno externo é reamostrado em 512 pontos igualmente espaçados em comprimento de arco, o que torna os parâmetros independentes do tamanho da lesão. Quatro técnicas foram comparadas, cada uma uma classe `Smoother`:

| Técnica | Domínio | Parâmetro |
| --- | --- | --- |
| `Gaussian` | coordenadas do contorno (filtro circular, feito via FFT) | σ, em amostras |
| `FourierDescriptors` | frequência (passa-baixas ideal) | harmônicos mantidos K |
| `DouglasPeucker` (`cv2.approxPolyDP`) | geométrico | tolerância ε (px) |
| `RasterMedian` | raster, sobre a máscara (`cv2.medianBlur`) | tamanho do kernel |

### 4.4. Assimetria

A máscara é recortada e alinhada pelos momentos de segunda ordem (`cv2.moments`), com o centroide no centro e o eixo maior na horizontal. A assimetria é `1 − IoU` entre a lesão e sua versão espelhada (0 = simétrica):

- `assim_eixo_maior` e `assim_eixo_menor`: reflexão em cada eixo principal;
- `assim_rot180`: rotação de 180° em torno do centroide;
- `assim_media`: média das duas reflexões.

### 4.5. Irregularidade da borda

| Medida | Definição | Forma lisa |
| --- | --- | --- |
| Compacidade | P² / (4πA) | 1 (círculo) |
| Solidez | A / área do casco convexo | 1 |
| Convexidade | perímetro do casco / P | 1 |
| Energia de alta frequência | fração da energia dos descritores de Fourier (sem DC) nos harmônicos \|k\| ≥ 8 | 0 |

A energia de alta frequência é invariante a translação, rotação e escala. Verificações com formas sintéticas (`tests.py`): círculo, elipse em vários ângulos (assimetria ≈ 0 em todos), "gota" (assimetria só no eixo menor) e estrela de 10 pontas.

**Viés do perímetro em pixels:** o perímetro medido sobre o contorno de pixels (`cv2.arcLength`) é inflado em cerca de 5 % (círculo sintético: compacidade 1,113 em vez de 1,0). Medidas calculadas sobre a máscara bruta carregam esse viés; por isso as medidas de fidelidade são calculadas após a suavização.

### 4.6. Avaliação

Dice, Jaccard, sensibilidade e especificidade contra as máscaras ISIC, nas 100 imagens de validação (média ± desvio-padrão). As medidas geométricas são avaliadas comparando a predição com a **referência processada da mesma forma** (por exemplo, referência também suavizada), pelo erro absoluto médio (`mae`) e pela correlação de postos de Spearman (`spearman`).

## 5. Experimentos e resultados

### 5.1. Com × sem pós-processamento

![Comparação](resultados_posprocessamento/comparacao_pos_processamento.png)

| Versão | Dice | Jaccard | Sensibilidade | Especificidade |
| --- | ---: | ---: | ---: | ---: |
| Bruta | 0,7936 ± 0,2333 | 0,7077 ± 0,2640 | 0,8112 | 0,9409 |
| Refinada | 0,8243 ± 0,2328 | 0,7509 ± 0,2577 | 0,8021 | 0,9656 |
| Refinada + suavizada (Fourier K = 8) | 0,8243 ± 0,2336 | 0,7512 ± 0,2586 | 0,8013 | 0,9668 |

O refinamento melhora 51 imagens e piora 13. A suavização não altera as métricas de segmentação, mas muda substancialmente as medidas geométricas:

| Medida | Bruta (ρ) | Refinada (ρ) | Refinada + Fourier (ρ) |
| --- | ---: | ---: | ---: |
| Assimetria média | 0,53 | 0,69 | 0,70 |
| Compacidade | 0,33 | 0,26 | **0,75** |
| Solidez | 0,53 | 0,44 | **0,69** |
| Convexidade | 0,01 | −0,04 | **0,62** |
| Energia de alta frequência | 0,47 | 0,39 | **0,61** |

ρ = correlação de Spearman entre a medida na predição e na referência (`resultados_posprocessamento/comparacao_medidas.csv`). O refinamento da máscara melhora a assimetria, mas **só a suavização torna as medidas de borda confiáveis**: sem ela, o ruído da borda de pixels domina a medida.

### 5.2. Contribuição de cada etapa

Cada configuração aplica um subconjunto das etapas de refinamento, isoladas e acumuladas.

![Contribuição de cada etapa](resultados_posprocessamento/contribuicao_etapas.png)

| Configuração | Dice |
| --- | ---: |
| Bruta | 0,7936 |
| Só abertura | 0,7937 |
| Só fechamento | 0,7937 |
| Abertura + fechamento | 0,7938 |
| Só preencher buracos | 0,7979 |
| Só seleção de região | 0,8180 |
| Abertura + fechamento + preencher | 0,7980 |
| Completo | **0,8243** |

A **seleção de região** responde pela maior parte do ganho (+0,024). Abertura e fechamento, isoladas ou combinadas, têm efeito desprezível (+0,0002), porque a máscara do Otsu é calculada sobre um canal já suavizado (σ = 8) e quase não tem ruído fino. O preenchimento de buracos dá +0,004.

### 5.3. Sensibilidade das operações morfológicas

![Sensibilidade morfológica](resultados_posprocessamento/sensibilidade_morfologia.png)

- Com abertura e fechamento do mesmo tamanho, o Dice varia menos de 0,005 entre 3 e 25 px (0,0020 para a elipse).
- Aberturas a partir de 41 px prejudicam, mais com `rect` (Dice 0,805 em 61 px) e `cross` (0,813) do que com `ellipse` (0,819), pois erodem lesões pequenas e finas.
- A melhor combinação testada de abertura × fechamento é **fechamento de 61 px sem abertura (Dice 0,835, +0,013)**, que une fragmentos da própria lesão. Esse tamanho (≈ 6 % do lado da imagem) pode preencher concavidades reais da borda, então a configuração conservadora de 9 × 9 foi mantida (seção 8).

### 5.4. Suavização do contorno

![Suavização](resultados_posprocessamento/suavizacao_sensibilidade.png)

Parâmetros em ordem crescente de alisamento (`suavizacao_resumo.csv`):

| Técnica | Parâmetro | Dice | Δ área (%) | Compacidade média | ρ compacidade |
| --- | --- | ---: | ---: | ---: | ---: |
| Sem suavização | | 0,8243 | 0 | 2,50 | |
| Gaussiano | σ = 4 | 0,8244 | −0,5 | 1,77 | 0,65 |
| Gaussiano | σ = 8 | 0,8221 | −1,6 | 1,55 | 0,74 |
| Gaussiano | σ = 16 | 0,8088 | −5,5 | 1,34 | 0,78 |
| Gaussiano | σ = 32 | 0,7559 | **−17,3** | 1,21 | 0,78 |
| Fourier | K = 15 | 0,8248 | −0,2 | 1,74 | 0,70 |
| Fourier | K = 8 | 0,8243 | −0,4 | 1,53 | 0,75 |
| Fourier | K = 5 | 0,8203 | −1,2 | 1,38 | 0,78 |
| Fourier | K = 3 | 0,8129 | −2,0 | 1,24 | 0,79 |
| Douglas-Peucker | ε = 5 | 0,8239 | −0,4 | 2,20 | 0,48 |
| Mediana | 31 | 0,8247 | −0,3 | 2,16 | 0,68 |

- O filtro **gaussiano encolhe a lesão**: ele atenua todos os harmônicos, inclusive o fundamental que define o tamanho da curva. Com σ = 32 a área cai 17 % e o Dice cai para 0,756.
- Os **descritores de Fourier** com corte abrupto preservam os harmônicos baixos (e portanto a área) e alcançam compacidade e fidelidade equivalentes ao gaussiano com muito menos encolhimento (K = 8: −0,4 % contra −1,6 % para σ = 8). O custo de um corte abrupto é o efeito de Gibbs (oscilações junto a cantos da forma).
- **Douglas-Peucker** e **mediana** preservam bem a área, mas reduzem pouco a irregularidade e dão correlações menores (ρ da compacidade 0,48 e 0,68).
- Todas as técnicas mantêm o Dice até o limiar em que a área começa a encolher; as medidas de borda melhoram progressivamente com o alisamento, então a escolha é um compromisso entre fidelidade da medida e preservação da forma.

### 5.5. Critério de seleção da região

| Critério | Dice médio | Melhoram | Pioram | Dice < 0,1 |
| --- | ---: | ---: | ---: | ---: |
| Sem seleção | 0,7980 | 29 | 8 | 2 |
| Maior | 0,8057 | 49 | 15 | 4 |
| **Central (área ≥ 10 % da maior)** | **0,8243** | 51 | 13 | 2 |
| Central (área ≥ 30 %) | 0,8148 | 50 | 14 | 3 |
| Central evitando componentes na borda | 0,7377 | 43 | 21 | 17 |

**Hipótese descartada:** a análise dos piores casos mostrou que o critério central às vezes escolhe um componente de fundo que contorna a lesão (o preenchimento de buracos então engole a lesão). Preferir componentes que não tocam a borda corrige esses casos (`ISIC_0019794`: Dice 0,00 → 0,85), mas 13 % das lesões de referência tocam a borda, e o Dice médio cai de 0,824 para 0,738. A regra não foi adotada (opção `avoid_border` mantida no código).

## 6. Configuração selecionada

| Etapa | Parâmetro | Valor |
| --- | --- | --- |
| Morfologia | Elemento estruturante | elipse 9 × 9 |
| | Ordem | abertura → fechamento |
| Região | Preenchimento de buracos | sim |
| | Critério | central, área ≥ 10 % da maior |
| Contorno | Reamostragem | 512 pontos |
| | Suavização | descritores de Fourier, K = 8 |

**Resultado:** Dice 0,794 → 0,824; Jaccard 0,708 → 0,751 (validação, 100 imagens).

## 7. Análise de falhas

### 7.1. Onde o pós-processamento piora a máscara

![Piores casos](resultados_posprocessamento/falhas_posprocessamento.png)

- **Erros grosseiros da segmentação (Parte 2):** em `ISIC_0036085`, `ISIC_0023508` e `ISIC_0021504` a referência é maior que a máscara bruta (por exemplo, 82 % da imagem contra 36 %), e a bruta já estava errada. O pós-processamento escolhe a região central entre fragmentos que cobrem a lesão só em parte e nada corrige o que o Otsu não encontrou.
- **Componente de fundo que envolve a lesão:** em `ISIC_0019794` e `ISIC_0036247` a lesão pequena é segmentada corretamente, mas existe um componente grande de fundo cujo centroide fica no centro. Ele é escolhido e o preenchimento de buracos engole a lesão (Dice 0,00). Evitar a borda corrige esses casos, mas prejudica o conjunto (seção 5.5).
- **Causa teórica:** a seleção por centroide e por área é uma propriedade global da região; ela não distingue um componente que contém a lesão de um que é a lesão. Isso exigiria uma informação adicional, como a textura ou a cor do interior.

### 7.2. Onde a suavização apaga irregularidade real

![Suavização apaga irregularidade](resultados_posprocessamento/falhas_suavizacao.png)

Nas referências, a suavização com K = 8 reduz em média **72,6 %** a energia de alta frequência (`perda_irregularidade_referencia.csv`). Os lóbulos pequenos da borda, que podem ser sinal clínico de irregularidade, são removidos junto com o ruído de pixels. A **ordenação entre lesões é preservada** (ρ = 0,61), mas o valor absoluto da medida não é comparável ao da borda bruta. O compromisso é inerente à suavização passa-baixas: o que separa ruído de irregularidade real é a escala, e K = 8 corta as estruturas com período menor que cerca de 1/8 do perímetro.

## 8. Limitações

- **Os parâmetros foram escolhidos e avaliados nas mesmas 100 imagens de validação**, as mesmas em que a Parte 2 escolheu o Otsu. Os ganhos reportados são otimistas. A escolha do critério `central` e de K = 8 deve ser confirmada em um conjunto separado (treino ou teste), com a configuração congelada.
- O fechamento de 61 px sozinho teve o melhor Dice entre as combinações testadas (+0,013), mas não foi adotado por risco de distorcer a borda; a decisão não foi testada com as medidas geométricas.
- As correlações de Spearman usam 100 imagens, e incluem imagens em que a segmentação falhou; nessas, a medida da forma não tem significado clínico.
- As medidas são avaliadas só contra a referência da ISIC, não contra um rótulo clínico de assimetria ou de irregularidade.
- O critério `central` supõe lesões aproximadamente centradas, o que vale para a ISIC 2018 mas não para imagens arbitrárias.

## 9. Organização dos arquivos

| Arquivo | Conteúdo |
| --- | --- |
| `state_machine.py` | Motor genérico de máquina de estados finita (reutilizável por outras etapas) |
| `preprocessing.py` | `Sample` (contexto do pipeline), `ElementShape` e o pré-processamento da Parte 1 (padronização e remoção de pelos) |
| `segmentation.py` | Segmentação da Parte 2 (canais, suavização, vinheta, Otsu e crescimento de regiões) e `SegmentationConfig` |
| `postprocessing.py` | Parte 3: etapas de refinamento, suavizadores, medidas, `SELECTED_CONFIG` e `full_workflow` |
| `evaluation.py` | `SegmentationMetrics` (Dice, Jaccard e demais) e `overlay_contours` |
| `dataset.py` | Pares imagem/referência, validação e cache das imagens processadas |
| `tests.py` | Testes de todos os módulos |
| `03_posprocessamento.ipynb` | Passo a passo, experimentos (exclusivos da Parte 3) e resultados |
| `resultados_posprocessamento/` | CSVs e figuras dos experimentos |
| `requirements.txt`, `requirements-dev.txt` | Dependências (a segunda inclui o `radon`, que mede a complexidade ciclomática, e o `ruff`, usado para formatar o código com `ruff format --line-length 120`) |

## 10. Para a Parte 4

O pipeline completo já é uma máquina de estados sobre um único contexto (`Sample`), então a integração é composição:

```python
from postprocessing import full_workflow
from preprocessing import Sample

result = full_workflow().execute(Sample(image=bgr, reference=reference))   # máscara, contorno e medidas
result.metrics()                                                          # Dice, Jaccard e demais métricas
```

`full_workflow(segmentation, config)` aceita outra `SegmentationConfig` (Otsu ou crescimento de regiões, outro canal ou suavização) e outra `SelectedConfig` (outras etapas de refinamento e outro suavizador), e `to_mermaid()` desenha a máquina resultante:

```mermaid
stateDiagram-v2
    state "Pré-processamento" as e0
    state "Segmentação otsu (S)" as e1
    state "Pós-processamento" as e2
    [*] --> e0
    e0 --> e1
    e1 --> e2
    e2 --> [*]
```

**O que já existe:** os estados e as configurações das três etapas; as métricas (`SegmentationMetrics`, com o Jaccard com limiar oficial da ISIC); a validação e o cache do dataset (`dataset.py`); os experimentos da Parte 3 como exemplo de execução e de agregação com `pandas` (ciclo de vida `PREPARAR → EXECUTAR → AGREGAR → SALVAR → PLOTAR`, que pode ser reaproveitado).

**O que falta (trabalho da Parte 4):** a execução em lote com combinações de técnicas, as estatísticas descritivas, os gráficos e tabelas comparativas e a análise global das falhas.

**Atenção:** as classes do pós-processamento (`Stage`, `Smoother`, `Measure`...) estão em `postprocessing.py`, mas os experimentos e a análise de falhas moram no notebook 03; copie a estrutura dele se precisar de algo parecido.

## 11. Padrão de código e migração das Partes 1 e 2

Convenções adotadas nos módulos (e que as Partes 1 e 2 vão seguir em um PR separado):

- identificadores em inglês; comentários, docstrings, textos e nomes de colunas e arquivos de resultado em português;
- constantes nomeadas e `Enum`s no lugar de números e strings soltos; dataclasses imutáveis para configurações e contextos;
- um estado (classe com `execute`) por etapa do pipeline, composto numa `StateMachine`;
- funções curtas (até cerca de 25 linhas), complexidade ciclomática baixa (`radon cc`: nenhuma função acima de A) e no máximo 3 níveis de aninhamento;
- código vetorizado em NumPy/OpenCV, sem laços sobre pixels.

Os módulos de pré-processamento e segmentação foram extraídos do código dos notebooks 01 e 02 e **conferidos contra ele**: imagem sem pelos, máscaras de Otsu e de crescimento de regiões, diagnósticos (limiar, semente) e as seis métricas são idênticos nas 100 imagens da validação, e o Dice e o Jaccard por imagem coincidem exatamente com as linhas da `bateria.csv` da Parte 2 (1.360 linhas de 40 configurações, diferença máxima 0). Os notebooks 01, 02 e `pipeline.ipynb` **não foram alterados** e ainda têm suas cópias; migrá-los é trocar as células de definição por `import`:

| Hoje, nos notebooks | Módulo |
| --- | --- |
| `padronizar_imagem`, `remover_pelos`, `preprocessar` | `preprocessing.py` (`Standardize`, `RemoveHair`, `PREPROCESSING`, `preprocess`) |
| `extrair_canais`, `suavizar`, `mascara_vinheta`, `preparar_canal` | `segmentation.py` (`extract_channels`/`extract_channel`, `Smoothing`, `vignette_mask`, estados `ExtractChannel`, `SmoothChannel`, `ExcludeVignette`) |
| `segmentar_otsu`, `segmentar_crescimento`, dicionários `PIPELINE_*` | `segmentation.py` (`OtsuThreshold`, `GrowRegion`, `SegmentationConfig`; `configuracao_final.json` lido por `from_json_dict`) |
| `metricas_segmentacao`, `sobrepor` | `evaluation.py` (`SegmentationMetrics`, `overlay_contours`) |
| `carregar_pares`, `validar_pares`, `caminho_cache`, `gerar_cache`, `carregar` | `dataset.py` (`load_pairs`, `validate_pairs`, `PreprocessedCache`, `Version`) |

Ficam para esse PR: o acesso ao Google Drive no Colab (`preparar_dataset` e a autenticação) e o código exclusivo de cada notebook (estudo de histogramas, grades de configurações, ranking, piores casos). As importações dos módulos no Colab também precisam de uma célula de preparação, já que abrir o notebook pelo GitHub não traz os `.py` vizinhos.

## 12. Referências

- Material de aula — PGC111 Processamento Digital de Imagens, FACOM/UFU.
- Gonzalez, R. C.; Woods, R. E. *Digital Image Processing*, 4ª ed., cap. 9 (morfologia) e cap. 11 (descritores de fronteira e de Fourier).
- Douglas, D.; Peucker, T. Algorithms for the reduction of the number of points required to represent a digitized line. *Cartographica*, 1973.
- ISIC 2018 Challenge — Task 1: Lesion Segmentation.
