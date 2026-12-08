# Segmentação de lesões de pele - Parte 2: Segmentação

## Sumário

- [1. Objetivos](#1-objetivos)
- [2. Dados e integração com a Parte 1](#2-dados-e-integração-com-a-parte-1)
- [3. Como executar](#3-como-executar)
- [4. Métricas de avaliação](#4-métricas-de-avaliação)
- [5. Espaços de cor](#5-espaços-de-cor)
- [6. Segmentação por Otsu](#6-segmentação-por-otsu)
- [7. Segmentação por crescimento de regiões](#7-segmentação-por-crescimento-de-regiões)
- [8. Experimentos e sensibilidade](#8-experimentos-e-sensibilidade)
- [9. Otsu x crescimento de regiões](#9-otsu-x-crescimento-de-regiões)
- [10. Efeito da remoção de pelos](#10-efeito-da-remoção-de-pelos)
- [11. Análise de falhas](#11-análise-de-falhas)
- [12. Limitações](#12-limitações)
- [13. Arquivos gerados](#13-arquivos-gerados)
- [14. Referências](#14-referências)

## 1. Objetivos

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
| Teste | 1.000 | Não usado nesta etapa. A avaliação final, com a configuração congelada, é feita uma única vez no pipeline integrado ([Parte 4](readme_parte4.md#5-resultados-do-pipeline-integrado)) |

O notebook utiliza a mesma pasta compartilhada do Google Drive da Parte 1 e aplica somente o pipeline final de pré-processamento, com a configuração selecionada pela Parte 1:

| Parâmetro | Valor |
| --- | --- |
| Maior dimensão da imagem | 1024 px (proporção preservada) |
| Elemento estruturante | retangular 9 x 9 |
| Limiar do Black Hat | 40 |
| Inpainting | Navier-Stokes, raio 1 |

## 3. Como executar

1. Instalar as dependências: `pip install -r requirements.txt` (no Colab elas já estão disponíveis).
2. Abrir `02_segmentacao.ipynb`.
   - **Colab:** a primeira célula de dados autentica a conta Google e baixa os ZIPs da pasta compartilhada (`DRIVE_FOLDER_ID`) para `/content/dataset`.
   - **Local:** colocar em `dados/` os ZIPs (ou as pastas extraídas) `ISIC2018_Task1-2_Validation_Input` e `ISIC2018_Task1_Validation_GroundTruth`.
3. Executar as células na ordem. As imagens pré-processadas pela Parte 1 ficam em cache (`dados/cache/`) e não são recalculadas.
4. Com `RERUN_EXPERIMENTS = False` (padrão), os CSVs já salvos em `resultados_segmentacao/` são reaproveitados e só as figuras são refeitas. Com `True`, todos os experimentos são recalculados (dezenas de minutos).
5. Os resultados ficam em `resultados_segmentacao/`; a configuração escolhida é exportada em `configuracao_final.json`, lida pelas Partes 3 e 4.

Os testes automáticos dos módulos (`segmentation.py` entre eles) rodam com `python tests.py`.

## 4. Métricas de avaliação

As máscaras previstas são comparadas pixel a pixel às máscaras oficiais da ISIC:

$$Dice = \frac{2VP}{2VP+FP+FN} \qquad Jaccard = \frac{VP}{VP+FP+FN}$$

$$Sensibilidade = \frac{VP}{VP+FN} \qquad Especificidade = \frac{VN}{VN+FP}$$

Também é reportado o **Jaccard com limiar**, métrica oficial do ISIC 2018 Task 1: o Jaccard de uma imagem é considerado 0 quando fica abaixo de 0,65.

A sensibilidade e a especificidade indicam o tipo de erro: sensibilidade baixa corresponde a **sub-segmentação** (só parte da lesão foi encontrada), e especificidade baixa, a **super-segmentação** (a máscara invadiu a pele).

## 5. Espaços de cor

Foram analisados 10 canais: R, G, B (RGB), H, S, V (HSV), L\*, a\*, b\* (CIELAB) e escala de cinza. Usando as máscaras de referência, os pixels de cada imagem foram separados em lesão e pele, e seus histogramas foram comparados. Os histogramas foram normalizados por imagem antes da soma, para que imagens com lesões grandes ou pequenas tivessem o mesmo peso.

![Histogramas lesão x pele por canal](resultados_segmentacao/histogramas_canais.png)

A separação foi medida pela **área de sobreposição** dos dois histogramas normalizados (Σ min(h_lesão, h_pele); 0 = separação perfeita, 1 = histogramas idênticos), calculada a partir de `histogramas_canais.csv`:

| Canal | B | S | G | Cinza | L\* | b\* | a\* | V | R | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sobreposição | **0,48** | **0,48** | **0,54** | 0,55 | 0,55 | 0,55 | 0,67 | 0,69 | 0,69 | 0,70 |

Canais candidatos para os experimentos: **B, G e S**, os três de menor sobreposição. A explicação física: a melanina absorve mais nos comprimentos de onda curtos, então a lesão fica mais escura no azul (B) e no verde (G) do que no vermelho (R), em que pele e lesão refletem de modo parecido. No HSV, a pele clara tem saturação baixa e a lesão pigmentada tem saturação alta, enquanto o brilho (V = max(R, G, B)) é dominado pelo canal R e separa pouco. O L\* e o cinza são combinações que incluem o R e por isso ficam atrás do B.

## 6. Segmentação por Otsu

**Pipeline**

```text
imagem sem pelos
  -> canal (B, G ou S)
  -> suavização (gaussiana ou mediana)
  -> exclusão da vinheta
  -> limiar de Otsu calculado só com os pixels válidos
  -> binarização pela polaridade (B, G: lesão <= t | S: lesão > t)
  -> máscara da lesão
```

O método de Otsu escolhe o limiar t que **maximiza a variância entre as classes** σ²_B(t) = ω₀(t) ω₁(t) [μ₀(t) − μ₁(t)]², o que equivale a minimizar a variância dentro das classes. Ele é ótimo quando o histograma é **bimodal**, com dois modos de tamanho comparável; essa hipótese é a origem da maior parte das falhas (seção 11).

- **Implementação:** `cv2.threshold` com `THRESH_OTSU`, aplicado ao vetor dos pixels válidos (fora da vinheta). `THRESH_BINARY_INV` é usado para os canais em que a lesão é escura.
- **Suavização:** um filtro passa-baixas antes do limiar reduz a variância dentro de cada região (textura da pele, pelos residuais), aproxima o histograma de dois modos estreitos e evita máscaras fragmentadas.

## 7. Segmentação por crescimento de regiões

A região cresce a partir de uma semente, anexando os vizinhos (conectividade 8) que satisfazem o predicado

$$Q(p): \; |f(p) - f(\text{semente})| \le \text{tolerância}$$

até que nenhum vizinho novo seja incluído.

- **Semente:** pixel central da imagem.
- **Implementação:** `cv2.floodFill` com `FLOODFILL_FIXED_RANGE`, para que cada pixel seja comparado com o valor da semente e não com o vizinho já anexado, o que evita que a região "escorra" por degradês suaves. Com `FLOODFILL_MASK_ONLY`, o resultado é escrito apenas na máscara.

## 8. Experimentos e sensibilidade

Todas as combinações dos fatores abaixo, nas 100 imagens de validação (`experimentos.csv` e `experimentos_extra.csv`, uma linha por imagem e configuração):

| Fator | Níveis |
| --- | --- |
| Método | Otsu, crescimento de regiões |
| Canal | B, G, S |
| Suavização | nenhuma; gaussiano σ em {1, 2, 4, 6, 8}; mediana em {5, 7, 9, 15} |
| Vinheta | sem, com |
| Tolerância (crescimento) | 12, 20, 36, 48, 70 |

**Melhores configurações** (`experimentos_ranking.csv`, média nas 100 imagens):

| Método | Canal | Suavização | Vinheta | Tol. | Dice | Jaccard | Jaccard limiar | Sens. | Espec. |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Otsu | S | gaussiano σ = 8 | removida | - | **0,794** | 0,708 | 0,583 | 0,811 | 0,941 |
| Otsu | S | gaussiano σ = 8 | mantida | - | 0,790 | 0,703 | 0,574 | 0,813 | 0,939 |
| Otsu | S | gaussiano σ = 6 | removida | - | 0,790 | 0,702 | 0,572 | 0,807 | 0,940 |
| Otsu | S | mediana 15 | removida | - | 0,786 | 0,697 | 0,568 | 0,799 | 0,941 |
| Crescimento | B | gaussiano σ = 6 | mantida | 48 | 0,723 | 0,624 | 0,483 | 0,785 | 0,753 |
| Crescimento | B | gaussiano σ = 8 | mantida | 48 | 0,722 | 0,623 | 0,468 | 0,788 | 0,749 |
| Crescimento | S | gaussiano σ = 8 | mantida | 48 | 0,723 | 0,626 | 0,467 | 0,786 | 0,748 |

**Sensibilidade dos parâmetros.** Cada painel varia um parâmetro e mantém os demais na configuração escolhida (círculo laranja); as barras são o desvio-padrão entre as imagens.

![Sensibilidade dos parâmetros da segmentação](resultados_segmentacao/sensibilidade_segmentacao.png)

| Método | Parâmetro | Dice mínimo | Dice máximo | Amplitude |
| --- | --- | ---: | ---: | ---: |
| Crescimento | tolerância (12 a 70) | 0,451 | 0,722 | **0,271** |
| Otsu | canal (B, G, S) | 0,629 | 0,794 | **0,164** |
| Crescimento | canal (B, G, S) | 0,657 | 0,723 | 0,066 |
| Otsu | σ gaussiano (1 a 8) | 0,774 | 0,794 | 0,020 |
| Crescimento | σ gaussiano (1 a 8) | 0,712 | 0,723 | 0,011 |
| Otsu | exclusão da vinheta | 0,790 | 0,794 | 0,003 |
| Crescimento | exclusão da vinheta | 0,722 | 0,722 | 0,000 |

- **A tolerância do crescimento é o parâmetro mais sensível.** Com tolerância baixa a região para antes de cobrir a lesão (sub-segmentação); o Dice sobe até 48 e cai em 70, quando a região começa a vazar para a pele. É o compromisso clássico do predicado de homogeneidade.
- **No Otsu, o canal é a decisão importante**; σ e vinheta mudam pouco. O Dice cresce de forma monotônica com σ, mas o ganho de 6 para 8 já é de só 0,004, por isso a busca parou em 8.
- **A exclusão da vinheta quase não muda a média**, porque só afeta as poucas imagens com moldura escura; ela foi mantida no Otsu porque nessas imagens a moldura desloca o limiar.

**Configurações escolhidas** (`configuracao_final.json`)

| Parâmetro | Otsu | Crescimento de regiões |
| --- | --- | --- |
| Canal | S | B |
| Suavização | gaussiano σ = 8 | gaussiano σ = 8 |
| Vinheta | removida | não removida |
| Tolerância | - | 48 |

## 9. Otsu x crescimento de regiões

![Otsu x crescimento](resultados_segmentacao/otsu_vs_crescimento.png)

As duas configurações escolhidas, nas mesmas 100 imagens de validação (`otsu_vs_crescimento.csv`, média ± desvio-padrão):

| Métrica | Otsu (S) | Crescimento (B) |
| --- | ---: | ---: |
| Dice | **0,794 ± 0,233** | 0,722 ± 0,267 |
| Jaccard | **0,708 ± 0,264** | 0,623 ± 0,285 |
| Jaccard com limiar (ISIC) | **0,583** | 0,468 |
| Sensibilidade | 0,811 | 0,788 |
| Especificidade | **0,941** | 0,748 |
| Tempo por imagem | 0,054 s | 0,027 s |

- O Otsu tem Dice maior em **69 das 100 imagens**; a diferença pareada é significativa (Wilcoxon pareado, W = 1424, p = 0,0002).
- A diferença vem quase toda da **especificidade** (0,94 x 0,75). Quando a semente central cai fora da lesão, o crescimento de regiões segmenta a pele inteira; o Otsu é global e não depende de um ponto inicial.
- No pipeline completo, com o pós-processamento da Parte 3, a vantagem do Otsu se mantém: +0,083 de Dice, 74 de 100 imagens, p < 0,001 ([Parte 4, seção 6](readme_parte4.md#6-contribuição-de-cada-etapa)).

**Decisão:** o **Otsu no canal S** foi escolhido como método definitivo, por apresentar o maior Dice médio, vencer na maior parte das imagens e não depender da posição da semente.

## 10. Efeito da remoção de pelos

Cada método finalista foi aplicado às imagens com e sem a remoção de pelos da Parte 1 (`efeito_remocao_pelos.csv`):

| Método | Dice com pelos | Dice sem pelos | Δ | melhorou / piorou | p (Wilcoxon) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Otsu (S, σ = 8) | 0,793 | 0,794 | +0,001 | 28 / 20 | 0,13 |
| Crescimento (B, σ = 8) | 0,717 | 0,722 | +0,005 | 19 / 21 | 0,95 |

O efeito médio é pequeno e não significativo. A explicação é que o desfoque gaussiano com σ = 8 já é um passa-baixas forte: os pelos têm poucos pixels de largura e são atenuados pela suavização do canal antes do limiar. A remoção de pelos importa nas imagens com muitos pelos grossos e na análise da borda (Parte 3), e a contribuição dela no pipeline completo é medida na [Parte 4](readme_parte4.md#6-contribuição-de-cada-etapa).

## 11. Análise de falhas

![Piores casos - Otsu](resultados_segmentacao/piores_otsu.png)

| Imagem | Dice | Sens. | Espec. | Mecanismo |
| --- | ---: | ---: | ---: | --- |
| ISIC_0019794 | 0,06 | 1,00 | 0,58 | Lesão pequena e vinheta clara de baixa saturação |
| ISIC_0036247 | 0,07 | 0,05 | 0,83 | Lesão difusa com saturação igual à da pele |
| ISIC_0023936 | 0,14 | 1,00 | 0,73 | Lesão pequena: histograma unimodal |
| ISIC_0012346 | 0,15 | 1,00 | 0,41 | Lesão quase invisível sob placa de contato |
| ISIC_0020999 | 0,25 | 0,72 | 0,61 | Sangue e pele avermelhada mais saturados que a lesão |
| ISIC_0021904 | 0,26 | 0,27 | 0,52 | Baixo contraste e fundo saturado |

- **Histograma unimodal (lesão pequena).** O Otsu sempre devolve um limiar, mesmo quando um dos modos quase não existe. Se a lesão ocupa poucos por cento da imagem (ISIC_0023936, ISIC_0019794), o termo ω₀ ω₁ (μ₀ − μ₁)² é maximizado dividindo a própria pele em duas partes (mais e menos saturada), e a lesão vai junto com metade da pele: sensibilidade 1,00 e especificidade baixa.
- **A hipótese "lesão = mais saturada" não vale.** O canal S foi escolhido pela separação média, mas a polaridade é fixa. Pele avermelhada, sangue (ISIC_0020999) ou eritema são mais saturados que uma lesão marrom-clara ou acinzentada, e lesões quase pretas têm saturação baixa (S = (max − min)/max cai quando todos os canais são pequenos). Nesses casos o limiar separa a pele, não a lesão.
- **Baixo contraste.** Em ISIC_0036247 e ISIC_0021904 as distribuições de lesão e pele no canal S se sobrepõem quase inteiramente. Nenhum limiar global em um único canal consegue separá-las; seria preciso textura ou informação espacial.
- **Artefatos de aquisição.** A placa de contato com gel (ISIC_0012346) cria bordas e reflexos com saturação própria, que formam um terceiro modo no histograma.

![Piores casos - crescimento de regiões](resultados_segmentacao/piores_crescimento.png)

- **Semente fora da lesão.** Nas quatro piores imagens (ISIC_0036328, ISIC_0019794, ISIC_0019049, ISIC_0012255) a lesão não está no centro. A semente cai na pele, e o predicado Q, que é verdadeiro para toda a pele homogênea, faz a região crescer pela pele inteira: sensibilidade ≈ 0 e especificidade ≈ 0. É uma limitação estrutural do método com semente fixa, não de parâmetro.
- **Lesão de baixo contraste com tolerância 48.** Em ISIC_0012346 e ISIC_0021037 a semente está na lesão, mas a diferença entre lesão e pele no canal B é menor que a tolerância. Com `FLOODFILL_FIXED_RANGE` todo pixel a menos de 48 níveis da semente é aceito, e a região vaza para a imagem toda (sensibilidade 1,00, especificidade ≈ 0). A tolerância alta que é ótima na média (seção 8) é ruim exatamente para as lesões de pouco contraste.

Essas falhas são tratadas parcialmente na Parte 3 (seleção da região central, preenchimento) e analisadas no conjunto de teste na [Parte 4, seção 8](readme_parte4.md#8-análise-global-de-falhas).

## 12. Limitações

- Canais e parâmetros foram escolhidos e comparados nas mesmas 100 imagens de validação; os valores desta parte são otimistas. A estimativa sem viés de otimização é a do teste, na Parte 4 (Dice 0,818 no pipeline completo, a 0,006 da validação).
- A polaridade do Otsu é fixa por canal. Escolher o lado do limiar por imagem (por exemplo, o lado que menos toca a borda) é o próximo passo natural.
- O crescimento de regiões usa uma única semente fixa no centro. Uma semente escolhida pelo próprio Otsu, ou várias sementes, resolveria as piores falhas, mas misturaria os dois métodos que esta parte compara.

## 13. Arquivos gerados

| Arquivo | Conteúdo |
| --- | --- |
| `histogramas_canais.csv` / `.png` | Histogramas normalizados de lesão e pele nos 10 canais |
| `experimentos.csv`, `experimentos_extra.csv` | Uma linha por imagem e configuração de toda a grade |
| `experimentos_ranking.csv` | Médias por configuração, ordenadas por Dice |
| `sensibilidade_segmentacao.png` | Painel de sensibilidade (um parâmetro por vez) |
| `otsu_por_imagem.csv`, `crescimento_por_imagem.csv` | Métricas por imagem nos três canais candidatos |
| `otsu_vs_crescimento.csv` / `.png` | Comparação das duas configurações finais |
| `efeito_remocao_pelos.csv`, `pelos_otsu.png`, `pelos_crescimento.png` | Com x sem remoção de pelos |
| `piores_otsu.png`, `piores_crescimento.png` | Piores casos de cada método |
| `configuracao_final.json` | Configuração escolhida, lida pelas Partes 3 e 4 |

## 14. Referências

1. OTSU, N. A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, v. 9, n. 1, p. 62-66, 1979. <https://doi.org/10.1109/TSMC.1979.4310076>.
2. ADAMS, R.; BISCHOF, L. Seeded region growing. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, v. 16, n. 6, p. 641-647, 1994. <https://doi.org/10.1109/34.295913>.
3. GONZALEZ, R. C.; WOODS, R. E. *Digital Image Processing*. 4. ed. Pearson, 2018. Cap. 6 (cor) e cap. 10 (segmentação: limiarização de Otsu e crescimento de regiões).
4. CODELLA, N. et al. *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).* arXiv:1902.03368, 2019. <https://arxiv.org/abs/1902.03368>.
5. ISIC. *2018 Challenge - Task 1: Lesion Segmentation.* <https://challenge.isic-archive.com/landing/2018/45/>.
6. OpenCV. *Image Thresholding* (`cv2.threshold`, `THRESH_OTSU`). <https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html>.
7. OpenCV. *Miscellaneous Image Transformations* (`cv2.floodFill`). <https://docs.opencv.org/4.x/d7/d1b/group__imgproc__misc.html>.
8. Material de aula - PGC111 Processamento Digital de Imagens, FACOM/UFU.
