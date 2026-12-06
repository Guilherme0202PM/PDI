# Segmentação de lesões de pele — Parte 2: Segmentação

## Objetivos

- Investigar os espaços de cor RGB, HSV e CIELAB e escolher os canais com maior separação entre lesão e pele.
- Implementar uma segmentação baseada em cor (Otsu).
- Implementar uma segmentação por crescimento de regiões.
- Comparar as duas abordagens com as máscaras de referência da ISIC.
- Avaliar e refinar os parâmetros.
- Medir o efeito da remoção de pelos da Parte 1 sobre a segmentação.
- Identificar e explicar casos de falha.

O pós-processamento morfológico das máscaras não faz parte desta etapa.

## 2. Dados e integração com a Parte 1

| Conjunto | Imagens | Uso nesta etapa |
| --- | ---: | --- |
| Validação | 100 | Escolha dos canais, experimentos com combinações de parâmetros e escolha das configurações |
| Teste | 1.000 | Avaliação final, executada uma única vez com a configuração congelada |

O notebook utiliza a mesma pasta compartilhada do Google Drive da Parte 1 e aplica somente o pipeline final de pré-processamento, com a configuração selecionada pela Parte 1:

| Parâmetro | Valor |
| --- | --- |
| Maior dimensão da imagem | 1024 px (proporção preservada) |
| Elemento estruturante | retangular 9 × 9 |
| Limiar do Black Hat | 40 |
| Inpainting | Navier-Stokes, raio 1 |


## 3. Métricas de avaliação

As máscaras previstas são comparadas pixel a pixel às máscaras oficiais da ISIC:

$$Dice = \frac{2VP}{2VP+FP+FN} \qquad Jaccard = \frac{VP}{VP+FP+FN}$$

$$Sensibilidade = \frac{VP}{VP+FN} \qquad Especificidade = \frac{VN}{VN+FP}$$

Também é reportado o **Jaccard com limiar**, métrica oficial do ISIC 2018 Task 1: o Jaccard de uma imagem é considerado 0 quando fica abaixo de 0,65.

A sensibilidade e a especificidade indicam o tipo de erro: sensibilidade baixa corresponde a **sub-segmentação** (só parte da lesão foi encontrada), e especificidade baixa, a **super-segmentação** (a máscara invadiu a pele).

## 4. Espaços de cor

Foram analisados 10 canais: R, G, B (RGB), H, S, V (HSV), L\*, a\*, b\* (CIELAB) e escala de cinza. Usando as máscaras de referência, os pixels de cada imagem foram separados em lesão e pele, e seus histogramas foram comparados. Os histogramas foram normalizados por imagem antes da soma, para que imagens com lesões grandes ou pequenas tivessem o mesmo peso.

![Histogramas lesão × pele por canal](resultados_segmentacao/histogramas_canais.png)

Canais candidatos para os experimentos: **B, G e S**.

## 5. Segmentação por Otsu

**Pipeline**

```text
imagem sem pelos
  → canal (B, G ou S)
  → suavização (gaussiana ou mediana)
  → exclusão da vinheta
  → limiar de Otsu calculado só com os pixels válidos
  → binarização pela polaridade (B, G: lesão ≤ t | S: lesão > t)
  → máscara da lesão
```

- **Implementação:** `cv2.threshold` com `THRESH_OTSU`, aplicado ao vetor dos pixels válidos. `THRESH_BINARY_INV` é usado para os canais em que a lesão é escura.

## 6. Segmentação por crescimento de regiões

A região cresce a partir de uma semente, anexando os vizinhos (conectividade 8) que satisfazem o predicado

$$Q(p): \; |f(p) - f(\text{semente})| \le \text{tolerância}$$

até que nenhum vizinho novo seja incluído.

- **Semente:** pixel central da imagem.
- **Implementação:** `cv2.floodFill` com `FLOODFILL_FIXED_RANGE`, para que cada pixel seja comparado com o valor da semente e não com o vizinho já anexado, o que evita que a região "escorra" por degradês suaves. Com `FLOODFILL_MASK_ONLY`, o resultado é escrito apenas na máscara.

## 7. Experimentos e sensibilidade

Todas as combinações dos fatores abaixo, nas 100 imagens de validação:

| Fator | Níveis |
| --- | --- |
| Método | Otsu, crescimento de regiões |
| Canal | B, G, S |
| Suavização | nenhuma; gaussiano σ ∈ {1, 2, 4, 6, 8}; mediana ∈ {5, 7, 9, 15} |
| Vinheta | sem, com |
| Tolerância (crescimento) | 12, 20, 36, 48, 70 |

**Configurações escolhidas**

| Parâmetro | Otsu | Crescimento de regiões |
| --- | --- | --- |
| Canal | S | B |
| Suavização | gaussiano σ = 8 | gaussiano σ = 8 |
| Vinheta | removida | não removida |
| Tolerância | — | 48 |

## 8. Otsu × crescimento de regiões

![Otsu × crescimento](resultados_segmentacao/otsu_vs_crescimento.png)

**Decisão:** o **Otsu no canal S** foi escolhido como método definitivo, por apresentar o maior Dice médio e vencer na maior parte das imagens.

## Análise de falhas

![Piores casos — Otsu](resultados_segmentacao/piores_otsu.png)

## Organização do código

O código reaproveitável está em módulos na raiz do repositório, e o notebook `02_segmentacao.ipynb` mantém só o que é exclusivo desta etapa (estudo dos canais, experimentos e análise dos resultados):

| Módulo | O que tem |
| --- | --- |
| `preprocessing.py` | pré-processamento da Parte 1 e o contexto `Sample` do pipeline |
| `segmentation.py` | canais, suavização, vinheta, Otsu, crescimento de regiões, `SegmentationConfig` e `FinalConfiguration` |
| `evaluation.py` | métricas (Dice, Jaccard, Jaccard com limiar...) e sobreposição de contornos |
| `dataset.py` | acesso aos ZIPs (Drive ou pasta local), pares imagem/referência e cache |
| `experiment.py` | ciclo de vida dos experimentos (máquina de estados) e avaliação em lote |

Cada experimento do notebook é uma classe (`ChannelHistogramStudy`, `QuickComparison`, `ConfigurationExperiments`, `FinalComparison`, `HairRemovalEffect`, `WorstCases`). Com `RERUN_EXPERIMENTS = False` ele reaproveita os CSVs de `resultados_segmentacao/` e só refaz as figuras; com `True` recalcula tudo. Os arquivos de resultado dos experimentos são `experimentos.csv`, `experimentos_extra.csv` e `experimentos_ranking.csv`, além de `otsu_por_imagem.csv`, `crescimento_por_imagem.csv`, `otsu_vs_crescimento.csv`, `efeito_remocao_pelos.csv`, `histogramas_canais.csv` e `configuracao_final.json`. Mais detalhes sobre o padrão de código em `readme_parte3.md`.

## Referências

- Material de aula — PGC111 Processamento Digital de Imagens, FACOM/UFU.
- Gonzalez, R. C.; Woods, R. E. *Digital Image Processing*, 4ª ed., cap. 10. (Leitura base indicada nos slides).
- [floodFill — OpenCV Laboratory documentation](https://opencv-laboratory.readthedocs.io/en/latest/nodes/imgproc/floodFill.html)
- [Python OpenCV — cv2.calcHist method (GeeksforGeeks)](https://www.geeksforgeeks.org/python/python-opencv-cv2-calchist-method/)
- [Splitting and Merging Channels with Python-OpenCV (GeeksforGeeks)](https://www.geeksforgeeks.org/python/splitting-and-merging-channels-with-python-opencv/)
- ISIC 2018 Challenge — Task 1: Lesion Segmentation.
