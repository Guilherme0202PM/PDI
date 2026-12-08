# Segmentação de lesões de pele - Parte 4: Integração, avaliação quantitativa e análise experimental

## Sumário

- [1. Objetivos](#1-objetivos)
- [2. Como executar](#2-como-executar)
- [3. Organização do código](#3-organização-do-código)
- [4. Metodologia](#4-metodologia)
- [5. Resultados do pipeline integrado](#5-resultados-do-pipeline-integrado)
- [6. Contribuição de cada etapa](#6-contribuição-de-cada-etapa)
- [7. Sensibilidade consolidada](#7-sensibilidade-consolidada)
- [8. Análise global de falhas](#8-análise-global-de-falhas)
- [9. Limitações e próximos passos](#9-limitações-e-próximos-passos)
- [10. Arquivos gerados](#10-arquivos-gerados)
- [11. Referências](#11-referências)

## 1. Objetivos

Integrar os módulos das Partes 1 a 3 num pipeline único, medir sua qualidade contra as máscaras de referência da ISIC 2018 e mostrar, com uma metodologia automatizada e reproduzível, quanto cada etapa contribui para o resultado final.

- Pipeline completo e executável por linha de comando ou notebook.
- Dice, Jaccard e a matriz de confusão por pixel (VP, FP, FN, VN), com precisão, taxas de erro e HD95.
- Todas as combinações liga/desliga das etapas e a contribuição individual de cada uma, com testes estatísticos.
- Consolidação das análises de sensibilidade das Partes 1 a 3.
- Estatística descritiva, gráficos comparativos, animações e análise global das falhas.

## 2. Como executar

```bash
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Coloque em `dados/` os ZIPs (ou as pastas extraídas) de validação e teste da ISIC 2018 Task 1: `ISIC2018_Task1-2_Validation_Input`, `ISIC2018_Task1_Validation_GroundTruth`, `ISIC2018_Task1-2_Test_Input` e `ISIC2018_Task1_Test_GroundTruth` (cerca de 2,6 GB extraídos). O treinamento não é necessário.

| Comando | O que faz | Tempo (12 núcleos) |
| --- | --- | --- |
| `python -m integration --workers 10 --rerun` | todos os experimentos -> `integration_results/` | ~12 min |
| `python -m integration` | relê os CSVs salvos e só refaz as figuras | ~30 s |
| `python -m integration --only ablation --rerun` | um único experimento | ~6 min |
| `python -m pipeline --subset teste --save-masks` | só o pipeline, gravando as máscaras em `dados/pipeline_masks/` | ~3 min |
| `python tests/test_integration.py` | 40 testes da Parte 4 (`python tests/test_modules.py` roda os 90 das Partes 1 a 3) | ~10 s |

O notebook `04_integration_evaluation.ipynb` chama as mesmas funções, mostra tabelas e figuras e gera as animações. Com `RERUN = False` ele reaproveita os resultados já salvos. Toda execução grava `integration_results/environment.json` (versões do Python e dos pacotes, semente e argumentos).

As animações usam o [manim](https://github.com/ManimCommunity/manim) sem LaTeX (apenas `Text`); o vídeo é gerado em MP4 (use `file_format="gif"` para GIF, bem maior).

## 3. Organização do código

Os módulos (em `src/`) fazem as contas; o notebook só chama funções e visualiza.

| Módulo | Responsabilidade |
| --- | --- |
| `pipeline.py` | `PipelineConfig` (Partes 1 -> 2 -> 3 numa máquina de estados), execução em lote e em paralelo, avaliação no tamanho original, `trace_pipeline` (saída de cada etapa) e linha de comando |
| `evaluation.py` | `ConfusionCounts` (VP/FP/FN/VN e as métricas derivadas), `dice_coefficient`, `jaccard_index`, `hausdorff_95`, `MaskEvaluation` e `error_map` |
| `ablation.py` | plano de fatores liga/desliga, exploração em árvore de todas as combinações e as análises de contribuição |
| `statistical_analysis.py` | resumo com IC bootstrap, macro x micro, Wilcoxon pareado, correção de Holm, Friedman + Nemenyi, Spearman |
| `consolidation.py` | leitura e padronização dos CSVs de sensibilidade das Partes 1 a 3 |
| `failure_analysis.py` | características por imagem, categorias de falha e correlações |
| `plots.py` | gráficos (paleta segura para daltonismo; VP = aqua, FP = laranja, FN = azul) |
| `animation.py` | cenas do manim: o pipeline etapa a etapa e a contribuição acumulada |
| `integration.py` | os quatro experimentos (sobre `experiment.py`) e o comando único de reprodução |

```mermaid
flowchart TD
    D["dados/ (ISIC 2018: validação e teste)"] --> P["pipeline.py: Partes 1 -> 2 -> 3"]
    P -->|"validação + teste, tamanho original"| E1["FinalPipelineExperiment"]
    P -->|"validação, 2^8 combinações x 2 métodos"| E2["AblationExperiment"]
    E1 -->|"métricas do teste"| E3["FailureExperiment"]
    R["resultados_* das Partes 1 a 3"] --> E4["SensitivityExperiment"]
    E1 & E2 & E3 & E4 --> O["integration_results/ (CSV + PNG)"]
    O --> N["04_integration_evaluation.ipynb + animações (manim)"]
```

## 4. Metodologia

### 4.1 Protocolo

| Conjunto | Imagens | Uso |
| --- | ---: | --- |
| Validação | 100 | escolhas das Partes 1 a 3 e análise de contribuição |
| Teste | 1.000 | avaliação final, usada uma única vez |

O teste não participou de nenhuma escolha de parâmetro, então o desempenho nele é uma estimativa sem viés de otimização.

### 4.2 Métricas por imagem

A máscara final é reamostrada (vizinho mais próximo) para o tamanho original e comparada com a referência original, como na avaliação oficial da ISIC 2018. As contagens de pixels VP, FP, FN e VN ficam em todas as tabelas, e as métricas são calculadas a partir delas:

| Métrica | Fórmula |
| --- | --- |
| Dice | 2VP / (2VP + FP + FN) |
| Jaccard | VP / (VP + FP + FN); `jaccard_limiar` vale 0 abaixo de 0,65 (regra da ISIC) |
| Precisão, sensibilidade, especificidade, acurácia | VP / (VP + FP), VP / (VP + FN), VN / (VN + FP), (VP + VN) / total |
| Taxa de FP, taxa de FN | FP / (FP + VN), FN / (FN + VP) |
| HD95 | 95º percentil das distâncias entre os contornos, nos dois sentidos (px); `hd95_rel` divide pela diagonal da imagem |

O HD95 complementa o Dice: uma borda serrilhada e uma mancha longe da lesão podem ter o mesmo Dice, mas não o mesmo HD95. Se só uma das máscaras é vazia, o HD95 vale a diagonal da imagem.

### 4.3 Agregação

- **Macro:** média das métricas por imagem (a média da ISIC).
- **Micro:** soma das contagens de todas as imagens e uma única métrica; imagens maiores pesam mais (a ISIC vai de ~0,5 a ~30 MP).
- **Micro com peso 1:** soma das contagens já divididas pela área de cada imagem.
- Para cada métrica: média, desvio-padrão, mediana, quartis, mínimo, máximo e IC 95% bootstrap (10.000 reamostragens, semente 42).

### 4.4 Contribuição de cada etapa

Cada etapa opcional é um fator liga/desliga: remover pelos, suavizar o canal, excluir a vinheta, abertura, fechamento, preencher buracos, selecionar região e suavizar o contorno. Padronização, extração do canal e limiarização são fixas. As 2^8 = 256 combinações são avaliadas para o Otsu (canal S) e para o crescimento de regiões (canal B), nas 100 imagens de validação, no tamanho padronizado (1024 px).

A exploração percorre a árvore de combinações em profundidade: cada prefixo comum de etapas é calculado uma única vez (cerca de 510 execuções de estado por imagem e método, em vez de 256 pipelines inteiros).

| Análise | Comparação pareada por imagem |
| --- | --- |
| remover do completo | pipeline completo x completo sem a etapa |
| adicionar ao vazio | nenhuma etapa + a etapa x nenhuma etapa |
| efeito principal | média de todas as combinações com a etapa x média das sem ela |
| caminho acumulado | as etapas ligadas uma a uma, na ordem do pipeline |

Cada diferença tem IC 95% bootstrap, teste de Wilcoxon pareado, correlação bisserial de postos (tamanho de efeito) e correção de Holm para as 8 etapas. As configurações "completo", "sem cada etapa" e "nenhuma etapa" são comparadas juntas pelo teste de Friedman com o pós-teste de Nemenyi (diagrama de diferença crítica).

## 5. Resultados do pipeline integrado

| Métrica (macro) | Validação (100) | Teste (1.000) | IC 95% no teste |
| --- | ---: | ---: | --- |
| Dice | 0,824 | **0,818** | 0,804 a 0,832 |
| Jaccard | 0,751 | **0,739** | 0,724 a 0,755 |
| Jaccard com limiar (ISIC) | 0,667 | **0,652** | 0,628 a 0,676 |
| Precisão | 0,918 | 0,918 | 0,906 a 0,930 |
| Sensibilidade | 0,801 | 0,795 | 0,780 a 0,809 |
| Especificidade | 0,967 | 0,961 | 0,953 a 0,969 |
| HD95 relativo | 0,082 | 0,083 | 0,076 a 0,090 |
| Imagens com Jaccard >= 0,65 | 76,0% | **75,2%** | |

- **Generalização:** a diferença validação -> teste é de 0,006 no Dice, dentro do IC. As escolhas feitas na validação não se ajustaram demais.
- **O erro dominante é a falta:** precisão 0,918 contra sensibilidade 0,795.
- **Macro x micro (teste):** Dice 0,818 (macro), 0,745 (micro) e 0,780 (micro com peso 1). A sensibilidade micro cai para 0,649: as imagens e lesões grandes são as mais subsegmentadas.
- Nenhuma máscara vazia em 1.000 imagens; 0,16 s por imagem.

### 5.1 Boas detecções nas condições difíceis

`best_by_condition` escolhe a melhor imagem do teste em cada condição difícil, para mostrar que os acertos não se limitam às imagens fáceis (`integration_results/examples/good_detections.png`):

| Condição | Imagens | Dice médio da condição | Melhor imagem | Dice |
| --- | ---: | ---: | --- | ---: |
| Lesão pequena (quartil de menor área) | 250 | 0,82 | ISIC_0019228 | 0,987 |
| Lesão grande (quartil de maior área) | 250 | 0,72 | ISIC_0019313 | 0,984 |
| Muitos pelos (10% com mais pelos) | 100 | 0,80 | ISIC_0019170 | 0,987 |
| Baixo contraste (quartil de menor ΔE) | 250 | 0,65 | ISIC_0019529 | 0,981 |
| Lesão tocando a borda | 151 | 0,68 | ISIC_0019320 | 0,984 |
| Vinheta visível (>= 20% da imagem) | 11 | 0,76 | ISIC_0021910 | 0,967 |

## 6. Contribuição de cada etapa

Otsu, validação, "remover do completo" (quanto o pipeline perde sem a etapa):

| Etapa | ΔDice | IC 95% | p (Holm) | melhorou / piorou |
| --- | ---: | --- | ---: | ---: |
| Suavizar canal | **+0,029** | +0,017 a +0,046 | < 0,001 | 87 / 11 |
| Selecionar região | +0,019 | -0,000 a +0,048 | 0,72 | 3 / 1 |
| Fechamento | +0,002 | +0,000 a +0,005 | < 0,001 | 61 / 20 |
| Remover pelos | +0,000 | -0,000 a +0,001 | 1,00 | 21 / 31 |
| Preencher buracos | 0,000 | 0 | 1,00 | 0 / 0 |
| Suavizar contorno | -0,000 | -0,001 a +0,001 | 1,00 | 50 / 48 |
| Excluir vinheta | -0,000 | -0,001 a +0,001 | 1,00 | 4 / 4 |
| Abertura | -0,000 | -0,000 a -0,000 | 0,055 | 32 / 62 |

Caminho acumulado (Otsu): nenhuma etapa 0,763 -> remover pelos +0,003 -> suavizar canal +0,024 -> excluir vinheta +0,003 -> abertura e fechamento +0,000 -> preencher buracos +0,004 -> selecionar região +0,026 -> suavizar contorno 0,000 = **0,824**.

- **A suavização do canal é a etapa essencial.** É a única cuja remoção leva o pipeline ao mesmo grupo de "nenhuma etapa" no diagrama de Nemenyi (Friedman χ² = 275, p < 10⁻⁵³, CD = 1,35).
- **A seleção da região é de grande efeito em poucos casos.** Acrescenta +0,026 no caminho acumulado e +0,030 sozinha, mas no pipeline completo muda só 4 imagens: nas outras o fechamento já deixa um único componente.
- **As etapas redundantes no Otsu:** remover pelos, excluir a vinheta, preencher buracos e suavizar o contorno não mudam o Dice do pipeline completo de forma significativa. A remoção de pelos ajuda sozinha (+0,003) e no crescimento de regiões (+0,008), mas no Otsu o desfoque gaussiano σ = 8 do canal já apaga os pelos finos.
- **A abertura é candidata a sair:** efeito principal de -0,004, e "sem abertura" tem o melhor posto médio do Friedman.
- **Otsu x crescimento de regiões:** +0,083 de Dice para o Otsu no pipeline completo (74 de 100 imagens, p < 0,001, r = 0,53).

Os efeitos das etapas de pós-processamento são pequenos no Dice (menos de 0,01). Elas são justificadas sobretudo pela forma do contorno (Parte 3), não pela sobreposição.

## 7. Sensibilidade consolidada

`integration_results/sensitivity/` reúne as análises de sensibilidade das três partes numa só tabela (`sensitivity.csv`) e num painel de gráficos pequenos. Na Parte 2, cada curva varia um parâmetro e mantém os demais na configuração escolhida. Maiores amplitudes (`sensitivity_ranges.csv`):

| Parte | Parâmetro | Métrica | Amplitude |
| --- | --- | --- | ---: |
| 1 | limiar do black-hat | Dice dos pelos | 0,50 |
| 2 | tolerância do crescimento de regiões | Dice | 0,27 |
| 1 | tamanho do elemento estruturante | Dice dos pelos | 0,24 |
| 2 | canal do Otsu (B, G, S) | Dice | 0,16 |
| 3 | σ da suavização gaussiana do contorno | Dice | 0,07 |

A segmentação é a etapa mais sensível aos parâmetros; o pós-processamento, a menos sensível. Na grade da Parte 3, um fechamento de 61 px chega a Dice 0,835 contra 0,824 da configuração escolhida (9 px), uma alternativa a investigar no teste.

## 8. Análise global de falhas

Conjunto de teste, categorias pelo erro dominante (sucesso = Jaccard >= 0,65):

| Categoria | Imagens | Dice médio | Perfil |
| --- | ---: | ---: | --- |
| Sucesso | 752 (75,2%) | 0,927 | lesões com bom contraste (ΔE médio 58) |
| Subsegmentação | 148 (14,8%) | 0,541 | lesões grandes (51% da imagem), 36% tocam a borda |
| Supersegmentação | 46 (4,6%) | 0,462 | lesões pequenas (14% da imagem) |
| Contorno impreciso | 29 (2,9%) | 0,637 | baixo contraste (ΔE médio 25) |
| Região errada | 25 (2,5%) | 0,041 | pele mais saturada que a lesão |

Correlação de Spearman com o Dice (todas com p de Holm < 0,001): contraste ΔE em CIELAB entre a lesão e a pele ao redor ρ = 0,51; fração da imagem ocupada pela lesão ρ = -0,25; lesão tocando a borda ρ = -0,22; fração de vinheta ρ = 0,15; fração de pelos ρ = 0,13. O Dice médio cai de 0,89 (quartil de maior contraste) para 0,65 (menor contraste), e de 0,84 para 0,68 quando a lesão toca a borda.

Os 8 piores casos são todos "região errada" com o mesmo mecanismo: a pele é mais saturada que a lesão (lesões quase pretas ou azuladas têm saturação baixa), e o Otsu no canal S, com a polaridade fixa (lesão = lado claro), segmenta a pele (`integration_results/failures/worst_cases.png`). Quando a lesão está no canto, a seleção da região central ainda escolhe uma mancha de pele, e a exclusão da vinheta corta a parte escura da lesão encostada na borda (`integration_results/examples/steps_ISIC_0023283.png`).

## 9. Limitações e próximos passos

- **A análise de contribuição usa a validação** (as mesmas imagens das escolhas) e o tamanho padronizado. Isso é aceitável porque ela compara configurações entre si, pareadas nas mesmas imagens, e não estima o desempenho: o viés de otimização é o mesmo para todas as configurações e se cancela na diferença. A estimativa de desempenho vem do teste, que não participou de nenhuma escolha, e a diferença validação -> teste (0,006 de Dice, dentro do IC) indica que esse viés é pequeno.
- **Polaridade fixa do Otsu:** causa as falhas de "região errada". Próximo passo: escolher o lado do limiar por imagem (por exemplo, o que menos toca a borda).
- **A seleção da região supõe a lesão perto do centro**, e as lesões que tocam a borda perdem a parte junto à moldura.
- **Abertura e fechamento de 61 px não foram alterados de propósito.** A remoção da abertura muda o Dice em menos de 0,001 (p de Holm = 0,055) e o fechamento de 61 px ganha 0,011 na validação, só no Dice; o fechamento grande também une a lesão a manchas vizinhas e altera a borda que a Parte 3 mede. Trocar a configuração depois de ver o resultado no teste transformaria o teste em mais um conjunto de ajuste e invalidaria a estimativa sem viés. Ficam como hipóteses para um novo ciclo, a decidir em validação cruzada no treino e só então confirmar num conjunto separado.

## 10. Arquivos gerados

| Pasta | Conteúdo |
| --- | --- |
| `integration_results/pipeline/` | `pipeline_validation.csv`, `pipeline_test.csv` (uma linha por imagem), `summary.csv`, `averaging.csv`, `pass_rate.csv`, ECDFs e boxplot |
| `integration_results/ablation/` | `ablation.csv` (100 imagens x 512 configurações), `contributions.csv`, `cumulative_path.csv`, `friedman*.csv`, `method_comparison.csv`, `configuration_ranking.csv`, cascatas, contribuições, curvas pareadas e diagramas de diferença crítica |
| `integration_results/failures/` | `failures.csv` (métricas + características + categoria por imagem), `categories.csv`, `correlations.csv`, `feature_bins.csv`, `category_features.csv` e a galeria dos piores casos |
| `integration_results/sensitivity/` | `sensitivity.csv`, `sensitivity_ranges.csv` e o painel de sensibilidade |
| `integration_results/examples/` | `good_detections.png` (melhor imagem por condição difícil) e as trilhas etapa a etapa dos exemplos escolhidos pelos dados e da pior imagem do teste |
| `integration_results/animations/` | `pipeline_steps` (melhor exemplo da validação), `pipeline_steps_hair` (imagem típica, com pelos), `pipeline_steps_low_contrast` (teste, baixo contraste), `pipeline_steps_grid` (quatro condições difíceis do teste ao mesmo tempo, cada uma com o seu medidor de Dice) e `contributions_otsu`, cada um em MP4 e em GIF leve (`video_to_gif`) |
| `integration_results/environment.json` | ambiente e argumentos da última execução |

## 11. Referências

1. CODELLA, N. et al. *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).* arXiv:1902.03368, 2019. <https://arxiv.org/abs/1902.03368>. (Protocolo de avaliação e Jaccard com limiar.)
2. ISIC. *2018 Challenge - Task 1: Lesion Segmentation.* <https://challenge.isic-archive.com/landing/2018/45/>.
3. DICE, L. R. Measures of the amount of ecologic association between species. *Ecology*, v. 26, n. 3, p. 297-302, 1945.
4. HUTTENLOCHER, D. P.; KLANDERMAN, G. A.; RUCKLIDGE, W. J. Comparing images using the Hausdorff distance. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, v. 15, n. 9, p. 850-863, 1993.
5. EFRON, B.; TIBSHIRANI, R. J. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.
6. WILCOXON, F. Individual comparisons by ranking methods. *Biometrics Bulletin*, v. 1, n. 6, p. 80-83, 1945.
7. KERBY, D. S. The simple difference formula: an approach to teaching nonparametric correlation. *Comprehensive Psychology*, v. 3, 2014. (Correlação bisserial de postos.)
8. HOLM, S. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, v. 6, n. 2, p. 65-70, 1979.
9. FRIEDMAN, M. The use of ranks to avoid the assumption of normality implicit in the analysis of variance. *Journal of the American Statistical Association*, v. 32, n. 200, p. 675-701, 1937.
10. DEMŠAR, J. Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, v. 7, p. 1-30, 2006. (Teste de Nemenyi e diagrama de diferença crítica.)
11. SPEARMAN, C. The proof and measurement of association between two things. *American Journal of Psychology*, v. 15, n. 1, p. 72-101, 1904.
12. SHARMA, G.; WU, W.; DALAL, E. N. The CIEDE2000 color-difference formula. *Color Research & Application*, v. 30, n. 1, p. 21-30, 2005. (Contraste ΔE em CIELAB.)
