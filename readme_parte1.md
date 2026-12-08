# Segmentação de lesões de pele - Parte 1: Aquisição e pré-processamento

Projeto acadêmico de Processamento Digital de Imagens (PDI) voltado à segmentação de lesões cutâneas em imagens dermatoscópicas, utilizando exclusivamente técnicas clássicas de processamento de imagens, sem redes neurais ou modelos pré-treinados.

Esta documentação apresenta a primeira etapa do projeto: aquisição, organização, padronização e pré-processamento das imagens, com ênfase na detecção e remoção de pelos, na comparação de métodos de reconstrução, na análise de sensibilidade dos parâmetros e na avaliação experimental dos resultados.

## Sumário

- [1. Objetivos](#1-objetivos)
- [2. Base de dados](#2-base-de-dados)
- [3. Ambiente e execução](#3-ambiente-e-execução)
- [4. Metodologia de pré-processamento](#4-metodologia-de-pré-processamento)
- [5. Metodologia experimental e métricas](#5-metodologia-experimental-e-métricas)
- [6. Experimentos e resultados](#6-experimentos-e-resultados)
- [7. Configuração selecionada](#7-configuração-selecionada)
- [8. Limitações e integração](#8-limitações-e-integração)
- [9. Organização dos resultados](#9-organização-dos-resultados)
- [10. Conclusão](#10-conclusão)
- [11. Referências](#11-referências)

## 1. Objetivos

O objetivo desta etapa é reduzir interferências que possam prejudicar a segmentação das lesões, preservando as informações cromáticas, estruturais e geométricas necessárias às etapas posteriores.

Os pelos presentes nas imagens dermatoscópicas podem atravessar a lesão, ocultar regiões de interesse e introduzir descontinuidades de intensidade. Entretanto, sua remoção indiscriminada também pode eliminar detalhes relevantes. Por isso, o trabalho investiga o equilíbrio entre a remoção dos artefatos e a preservação da imagem.

### Objetivos específicos

- Adquirir e organizar imagens e máscaras de referência da base ISIC 2018.
- Automatizar o acesso ao dataset compartilhado entre os integrantes.
- Verificar a correspondência entre imagens e máscaras e padronizar suas dimensões.
- Implementar a detecção de pelos por fechamento morfológico, Black Hat, limiarização e dilatação.
- Comparar os métodos de inpainting Telea e Navier-Stokes, incluindo uma referência sem remoção de pelos.
- Avaliar quantitativamente a detecção e a reconstrução em cenários controlados com pelos sintéticos.
- Investigar a sensibilidade dos parâmetros e otimizar suas combinações.
- Verificar a preservação de imagens aparentemente sem pelos e analisar falhas em imagens reais.
- Disponibilizar o notebook e os resultados experimentais para a integração com as demais etapas.

O escopo desta etapa não inclui diagnóstico clínico, classificação de lesões ou implementação da segmentação final.

## 2. Base de dados

Foi selecionada a base **ISIC 2018 Challenge - Task 1: Lesion Segmentation**, por disponibilizar imagens dermatoscópicas e máscaras de referência da região das lesões.

- [Descrição oficial da Task 1](https://challenge.isic-archive.com/landing/2018/45/)
- [Página oficial de downloads](https://challenge.isic-archive.com/data/#2018)

| Conjunto | Imagens | Finalidade neste projeto |
| --- | ---: | --- |
| Treinamento | 2.594 | Desenvolvimento, experimentos piloto, otimização e confirmação em novas amostras |
| Validação | 100 | Verificação inicial da aquisição e da integridade dos dados; disponível para avaliação integrada |
| Teste | 1.000 | Reservado para avaliação final da segmentação |
| **Total** | **3.694** | |

Os seis arquivos ZIP correspondentes às imagens e máscaras da Task 1 foram disponibilizados em uma pasta compartilhada no Google Drive.

```text
ISIC2018_Task1-2_Training_Input.zip
ISIC2018_Task1_Training_GroundTruth.zip
ISIC2018_Task1-2_Validation_Input.zip
ISIC2018_Task1_Validation_GroundTruth.zip
ISIC2018_Task1-2_Test_Input.zip
ISIC2018_Task1_Test_GroundTruth.zip
```

Os arquivos de imagens são compartilhados pelas Tasks 1 e 2 do desafio, mas somente as máscaras da Task 1 são necessárias para este projeto. As máscaras da Task 2 representam atributos dermatoscópicos específicos, e não a segmentação integral da lesão.

### 2.1. Aquisição e organização

O notebook utiliza a API do Google Drive para autenticar o usuário, listar o conteúdo da pasta pelo identificador e transferir os arquivos selecionados diretamente ao armazenamento temporário do Google Colab (`/content/dataset`). Após a extração, a cópia temporária do ZIP é removida, preservando o arquivo original compartilhado.

Essa abordagem evita a necessidade de criar atalhos no Meu Drive, manter cópias individuais do dataset ou realizar downloads manuais em cada computador. A transferência para a máquina virtual continua necessária e depende da conexão, do espaço disponível e das permissões de acesso à pasta.

### 2.2. Associação e validação

Cada imagem foi associada à sua máscara pelo identificador ISIC:

```text
ISIC_0012255.jpg
ISIC_0012255_segmentation.png
```

O conjunto de validação foi submetido às seguintes verificações:

- Existência de uma máscara correspondente a cada imagem.
- Leitura dos arquivos pelo OpenCV.
- Correspondência entre as dimensões da imagem e da máscara.
- Presença exclusiva dos valores 0 (fundo) e 255 (lesão) nas máscaras.

| Verificação | Resultado |
| --- | ---: |
| Imagens de validação encontradas | 100 |
| Máscaras de validação encontradas | 100 |
| Pares válidos | 100 |
| Pares inválidos | 0 |
| Pares de treinamento associados | 2.594 |

A validação completa de leitura e valores binários foi registrada para os 100 pares de validação. Para o treinamento, o notebook registra a associação dos 2.594 pares, não uma auditoria equivalente de todos eles. O conjunto de teste não foi processado nos experimentos individuais aqui descritos.

## 3. Ambiente e execução

A implementação foi desenvolvida em Python, utilizando o Google Colab e bibliotecas de processamento digital de imagens e análise de dados.

| Biblioteca | Finalidade |
| --- | --- |
| OpenCV (`cv2`, versão 4.14.0 na execução registrada; o `requirements.txt` fixa a 5.1, e o inpainting pode variar em detalhes de implementação, mudando levemente PSNR e SSIM) | Leitura, redimensionamento, morfologia, limiarização e inpainting |
| NumPy (2.4.6) | Operações matriciais, máscaras e geração de números pseudoaleatórios |
| Pandas (2.2.3) | Organização e análise dos resultados experimentais |
| scikit-image | PSNR e SSIM |
| Matplotlib | Visualizações e gráficos |
| tqdm | Acompanhamento do progresso dos experimentos |
| Google API Python Client e Google Auth | Acesso autenticado ao dataset compartilhado |
| pathlib, zipfile, shutil, itertools, time e json | Gerenciamento de arquivos, combinações experimentais, medição de tempo e exportação |

### Como reproduzir

1. Abrir o notebook `01_Preprocessamento.ipynb` no Google Colab (ou localmente, com os ZIPs da ISIC em `dados/` e as dependências de `requirements.txt`).
2. Obter permissão de leitura na pasta compartilhada do dataset ou disponibilizar os seis ZIPs oficiais em outra pasta e informar seu identificador em `FOLDER_ID`.
3. No Colab, autorizar a conta Google quando a primeira célula pedir; localmente, a autenticação não é necessária.
4. Executar as células de aquisição, organização e validação, seguidas das células de pré-processamento e experimentação, na ordem apresentada.
5. Ao final, no Colab, a última célula gera e baixa o arquivo `resultados_preprocessamento.zip`; localmente, os resultados ficam na pasta `resultados_preprocessamento/`. Com `RERUN_EXPERIMENTS = False`, os CSVs já salvos são reaproveitados e só as figuras são refeitas.

Os experimentos não requerem GPU, treinamento de modelos ou redes neurais. As sementes utilizadas na geração dos pelos e na seleção aleatória das amostras são registradas no notebook. Tempos de processamento podem variar conforme o ambiente de execução.

## 4. Metodologia de pré-processamento

### 4.1. Pipeline

```mermaid
flowchart TD
    A[Imagem dermatoscópica original] --> B[Padronização da resolução]
    B --> C[Conversão para escala de cinza]
    C --> D[Fechamento morfológico]
    D --> E[Transformação Black Hat]
    C --> E
    E --> F[Limiarização binária]
    F --> G[Dilatação da máscara de pelos]
    G --> H[Inpainting]
    B --> H
    H --> I[Imagem colorida pré-processada]
```

A máscara de referência da lesão é mantida separada desse fluxo. Ela não é utilizada para identificar ou remover pelos.

### 4.2. Padronização da resolução

A inspeção inicial revelou grande diversidade de resoluções, incluindo imagens de 640 x 480, 2048 x 1536, 3072 x 2304 e 6708 x 4439 pixels. Um elemento estruturante fixo representa proporções diferentes em imagens de tamanhos distintos.

Para os experimentos, o maior lado foi padronizado para **1024 pixels**, preservando a proporção original:

$$s = \frac{1024}{\max(H,W)}$$

$$H' = \operatorname{round}(sH), \qquad W' = \operatorname{round}(sW)$$

| Operação | Interpolação utilizada |
| --- | --- |
| Redução de imagens | `cv2.INTER_AREA` |
| Ampliação de imagens | `cv2.INTER_LINEAR` |
| Redimensionamento de máscaras, quando fornecidas à função | `cv2.INTER_NEAREST` |

O vizinho mais próximo evita a introdução de valores intermediários nas máscaras binárias. A função `standardize_image()` (`src/preprocessing.py`) aplica as mesmas dimensões à imagem; para a máscara, o `Standardize` usa o vizinho mais próximo.

Essa escolha uniformiza a escala computacional, mas não garante a mesma escala física dos pelos. A resolução de 1024 pixels foi mantida fixa nos experimentos; não foi realizada uma comparação quantitativa entre resoluções alternativas.

### 4.3. Conversão para escala de cinza

A conversão BGR -> escala de cinza simplifica a detecção de estruturas escuras por intensidade. O processamento de detecção ocorre nessa representação, enquanto o inpainting é aplicado à imagem colorida, preservando a possibilidade de segmentação posterior baseada em cor.

### 4.4. Fechamento morfológico

O fechamento é composto por uma dilatação seguida de uma erosão, utilizando um elemento estruturante $B$:

$$I \bullet B = (I \oplus B) \ominus B$$

A operação tende a preencher estruturas escuras estreitas, dependendo da forma e do tamanho do elemento estruturante. Essa propriedade é explorada para destacar possíveis pelos.

### 4.5. Transformação Black Hat

A transformação Black Hat corresponde à diferença entre o fechamento e a imagem original em escala de cinza:

$$BH(I) = (I \bullet B) - I$$

A diferença realça estruturas localmente escuras que foram reduzidas pelo fechamento. Entretanto, não distingue semanticamente pelos de pigmentações, marcações, réguas ou outras estruturas com características semelhantes.

### 4.6. Limiarização e dilatação

A resposta do Black Hat é convertida em uma máscara binária por um limiar $T$:

$$M(x,y) = \begin{cases}255, & BH(x,y)>T \\ 0, & BH(x,y)\leq T\end{cases}$$

A máscara é dilatada uma vez com um elemento estruturante de 3 x 3 pixels, para ampliar a cobertura das estruturas identificadas. A dilatação também pode incluir pixels vizinhos que não pertencem aos pelos, o que afeta a precisão medida pixel a pixel.

### 4.7. Inpainting

O inpainting estima o conteúdo dos pixels marcados pela máscara a partir das regiões vizinhas da imagem colorida. Foram comparados dois métodos clássicos:

| Método | Fundamentação | Implementação |
| --- | --- | --- |
| Telea | Propagação de informação da vizinhança por uma abordagem de Fast Marching | `cv2.INPAINT_TELEA` |
| Navier-Stokes | Reconstrução inspirada na dinâmica de fluidos e na continuidade de estruturas e isófotas | `cv2.INPAINT_NS` |

Nenhum dos métodos utiliza redes neurais. A reconstrução é uma estimativa, não uma recuperação garantida dos pixels originalmente ocultos.

## 5. Metodologia experimental e métricas

### 5.1. Pelos sintéticos e referência conhecida

As máscaras oficiais da ISIC representam a lesão, e não os pelos. Portanto, não seria metodologicamente correto utilizá-las como referência para medir a detecção de pelos.

Para viabilizar a avaliação quantitativa da remoção, foi implementada a função `adicionar_pelos_sinteticos()`, que gera curvas quadráticas de Bézier:

$$C(t) = (1-t)^2P_0 + 2(1-t)tP_1 + t^2P_2, \qquad 0\leq t\leq 1$$

Cada curva utiliza três pontos pseudoaleatórios, 100 amostras ao longo da trajetória e espessuras inteiras entre 1 e 4 pixels. As curvas são rasterizadas em uma máscara binária e os pixels correspondentes da imagem original têm suas intensidades multiplicadas por 0,2.

Assim, são obtidos três elementos conhecidos: imagem de referência antes da inserção, imagem com interferência artificial e máscara exata da interferência inserida.

O algoritmo é aplicado à imagem com pelos sintéticos, sem acesso à máscara de referência durante a detecção. A imagem reconstruída e a máscara estimada são comparadas às respectivas referências apenas durante a avaliação.

Foram utilizados cenários com 5, 15 e 30 curvas, representando diferentes níveis artificiais de interferência. Esses valores não constituem categorias clínicas de densidade capilar.

### 5.2. Métricas de reconstrução e preservação

| Métrica | Interpretação | Sentido desejado |
| --- | --- | --- |
| PSNR (dB) | Fidelidade global da imagem reconstruída em relação à referência | Maior |
| SSIM | Similaridade estrutural entre a referência e a reconstrução | Próximo de 1 |
| MAE na região dos pelos | Erro absoluto médio nos pixels cobertos pelas curvas sintéticas | Menor |
| MAE fora dos pelos | Alteração absoluta média nas regiões não cobertas pelas curvas sintéticas | Menor |
| Tempo de processamento (s) | Tempo medido com `time.perf_counter()` no bloco de processamento | Menor |

O PSNR é calculado a partir do erro quadrático médio (MSE), considerando imagens de 8 bits:

$$PSNR = 10\log_{10}\left(\frac{255^2}{MSE}\right)$$

O erro absoluto médio em uma região $R$ considera os canais da imagem:

$$MAE_R = \frac{1}{3|R|}\sum_{p\in R}\sum_{c=1}^{3}|I(p,c)-\hat I(p,c)|$$

A avaliação regional evita que uma grande quantidade de pixels preservados esconda erros localizados. O SSIM foi calculado pelo scikit-image com `channel_axis=2` e `data_range=255`.

### 5.3. Métricas de detecção

Considerando VP (verdadeiros positivos), FP (falsos positivos) e FN (falsos negativos) em relação à máscara **dos pelos sintéticos**:

$$Dice = \frac{2VP}{2VP+FP+FN}$$

$$Jaccard = \frac{VP}{VP+FP+FN}$$

$$Precisão = \frac{VP}{VP+FP}, \qquad Recall = \frac{VP}{VP+FN}$$

A precisão mede a proporção da máscara detectada que coincide com os pelos inseridos; o recall mede a cobertura dos pixels efetivamente inseridos. Um recall alto isoladamente não implica boa detecção, pois é possível detectar grande parte da imagem e produzir muitos falsos positivos.

> **Importante:** Dice e Jaccard apresentados nesta documentação avaliam os pelos sintéticos. Não representam o desempenho da segmentação das lesões. A avaliação da lesão requer as máscaras oficiais da ISIC e a integração com a etapa 2.

## 6. Experimentos e resultados

Os resultados desta seção foram transcritos das saídas executadas do notebook final. Não são projeções ou valores simulados de desempenho: a interferência capilar é sintética, mas os resultados das métricas foram efetivamente calculados sobre imagens dermatoscópicas processadas.

### 6.1. Visão geral do desenho experimental

| Experimento | Desenho | Avaliações registradas |
| --- | --- | ---: |
| E01 - Reconstrução inicial | 1 imagem, 10 pelos, 3 configurações | 3 |
| E02 - Comparação piloto | 4 imagens x 3 quantidades x 3 configurações | 36 |
| E03 - Sensibilidade | 4 casos com 15 pelos x 22 variações unifatoriais | 88 |
| Otimização por busca em grade | 12 casos do piloto x 24 configurações | 288 |
| E04 - Confirmação ampliada | 8 novas imagens x 3 quantidades x 2 sementes x 5 configurações | 240 |
| E05 - Preservação sem pelos inseridos | 8 imagens x 4 configurações de remoção | 32 |
| E06 - Pelos naturais | 8 imagens, comparação visual de duas versões | Qualitativo |
| E07 - Análise de falhas | 6 imagens com outras interferências e inspeção dos piores casos de E04 | Qualitativo e reanálise quantitativa |

As avaliações do piloto, da sensibilidade e da otimização reutilizam imagens e, em alguns casos, configurações. As 240 avaliações de E04 correspondem a 48 cenários sintéticos construídos sobre oito imagens distintas, e não a 240 imagens independentes.

### 6.2. E01 - Inserção e remoção de pelos sintéticos

**Objetivo:** verificar o funcionamento do procedimento completo e demonstrar a possibilidade de comparar a reconstrução com uma referência conhecida.

Foi utilizada a primeira imagem da amostra piloto, com 10 pelos sintéticos e semente 42. As três configurações avaliadas foram: ausência de remoção, Telea e Navier-Stokes, ambos com kernel retangular de 17 x 17, limiar 10 e raio 3.

| Método | PSNR (dB) | SSIM | MAE nos pelos | MAE fora dos pelos |
| --- | ---: | ---: | ---: | ---: |
| Sem tratamento | 21,7169 | 0,9178 | 98,5632 | 0,0000 |
| Telea | 27,3185 | 0,8305 | 10,2523 | 4,3408 |
| Navier-Stokes | 27,8836 | 0,8485 | 9,3905 | 3,8743 |

A máscara de detecção obteve Dice de 0,1739, Jaccard de 0,0953, precisão de 9,53% e recall de 100%.

**Análise:** ambos os métodos reduziram o erro na região ocupada pelos pelos, porém o SSIM ficou abaixo do cenário sem tratamento. A detecção inicial era excessivamente abrangente, comprometendo a preservação das estruturas originais.

### 6.3. E02 - Comparação quantitativa piloto

**Objetivo:** avaliar o comportamento inicial dos métodos em diferentes imagens e níveis de interferência.

Foram selecionadas quatro imagens de treinamento: `ISIC_0000189`, `ISIC_0000232`, `ISIC_0010063` e `ISIC_0015013`. Cada imagem recebeu 5, 15 e 30 pelos sintéticos, com sementes de 42 a 45 associadas às imagens. As três configurações foram aplicadas aos mesmos 12 casos, totalizando 36 avaliações.

| Métrica média | Sem tratamento | Telea | Navier-Stokes |
| --- | ---: | ---: | ---: |
| PSNR (dB) | 20,4439 | 29,9104 | 30,6119 |
| SSIM | 0,8804 | 0,8564 | 0,8746 |
| MAE nos pelos | 116,9918 | 7,1555 | 6,5138 |
| MAE fora dos pelos | 0,0000 | 3,3701 | 2,9412 |
| Dice dos pelos | 0,0000 | 0,2367 | 0,2367 |
| Jaccard dos pelos | 0,0000 | 0,1412 | 0,1412 |
| Precisão | 0,00% | 14,12% | 14,12% |
| Recall | 0,00% | 100,00% | 100,00% |
| Tempo médio (s) | 0,0002 | 0,5466 | 0,4584 |

**Análise:** Navier-Stokes apresentou maior PSNR e menores erros regionais que Telea. Entretanto, o recall de 100% combinado com precisão de apenas 14,12% indicou que aproximadamente 85,88% dos pixels detectados, em média por caso, estavam fora da máscara dos pelos inseridos.

Parte dessa diferença pode decorrer de pelos naturais preexistentes e da dilatação da máscara, além da detecção de texturas e pigmentações. Portanto, esses pixels não devem ser interpretados automaticamente como estruturas da lesão destruídas. O MAE fora dos pelos e o SSIM, contudo, confirmam que ocorreram alterações relevantes fora das interferências sintéticas.

Esse resultado motivou a análise de sensibilidade e a otimização dos parâmetros, com prioridade para a preservação estrutural.

### 6.4. E03 - Análise de sensibilidade

**Objetivo:** determinar a influência dos parâmetros sobre a detecção e a reconstrução, variando um fator por vez e mantendo os demais na configuração inicial.

A configuração de referência foi kernel retangular 17 x 17, limiar 10, raio 3 e Telea. Foram utilizados os quatro casos piloto contendo 15 pelos. As 22 variações, incluindo repetições da configuração de referência, produziram 88 avaliações.

| Parâmetro | Valores testados |
| --- | --- |
| Tamanho do elemento estruturante | 5, 9, 13, 17, 21, 25 |
| Limiar | 5, 10, 15, 20, 25, 30 |
| Raio do inpainting | 1, 3, 5, 7, 9 |
| Formato | Retangular, elíptico, cruz |
| Método | Telea, Navier-Stokes |

#### Influência do tamanho do elemento estruturante

| Kernel | PSNR (dB) | SSIM | Recall | MAE nos pelos | MAE fora dos pelos |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 24,3672 | 0,9224 | 0,7414 | 40,9011 | 0,7780 |
| 9 | 32,6113 | 0,9061 | 0,9976 | 5,8572 | 1,7421 |
| 13 | 31,1329 | 0,8763 | 1,0000 | 6,3113 | 2,6214 |
| 17 | 29,9144 | 0,8567 | 1,0000 | 7,0948 | 3,3687 |
| 21 | 28,8709 | 0,8415 | 1,0000 | 7,8363 | 4,0929 |
| 25 | 28,0617 | 0,8300 | 1,0000 | 8,5170 | 4,7423 |

O kernel 5 x 5 apresentou menor cobertura dos pelos; o kernel 9 x 9 apresentou o maior PSNR nesta variação. Kernels maiores aumentaram o erro fora dos pelos, indicando maior alteração de estruturas da imagem.

#### Influência do limiar

| Limiar | PSNR (dB) | SSIM | Precisão | Recall | MAE fora dos pelos |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 27,4735 | 0,7962 | 0,0742 | 1,0000 | 6,0308 |
| 10 | 29,9144 | 0,8567 | 0,1425 | 1,0000 | 3,3687 |
| 15 | 31,9428 | 0,9018 | 0,2272 | 1,0000 | 2,0065 |
| 20 | 33,7555 | 0,9331 | 0,3156 | 1,0000 | 1,2421 |
| 25 | 35,3549 | 0,9539 | 0,3989 | 1,0000 | 0,7938 |
| 30 | 36,5828 | 0,9670 | 0,4679 | 0,9974 | 0,5310 |

O aumento do limiar reduziu detecções de baixo contraste e melhorou a preservação estrutural. Como o melhor desempenho observado ocorreu no limite superior testado (30), o valor 40 foi incluído na busca em grade posterior.

#### Influência do raio do inpainting

| Raio | PSNR (dB) | SSIM | MAE nos pelos | MAE fora dos pelos |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 29,9547 | 0,8570 | 7,1776 | 3,2583 |
| 3 | 29,9144 | 0,8567 | 7,0948 | 3,3687 |
| 5 | 29,8164 | 0,8524 | 7,2424 | 3,4718 |
| 7 | 29,7372 | 0,8489 | 7,3877 | 3,5327 |
| 9 | 29,6486 | 0,8457 | 7,5555 | 3,5853 |

Raios maiores não ofereceram vantagens nesta configuração. O raio 1 favoreceu a preservação, enquanto o raio 3 apresentou o menor erro na região dos pelos. As métricas de detecção permaneceram iguais, pois o raio atua após a construção da máscara.

#### Influência do formato e do método

| Formato | PSNR (dB) | SSIM | Dice dos pelos | MAE fora dos pelos |
| --- | ---: | ---: | ---: | ---: |
| Retangular | 29,9144 | 0,8567 | 0,2458 | 3,3687 |
| Elíptico | 30,7257 | 0,8696 | 0,2730 | 2,8552 |
| Cruz | 31,7674 | 0,9014 | 0,3460 | 1,9319 |

| Método | PSNR (dB) | SSIM | MAE nos pelos | MAE fora dos pelos |
| --- | ---: | ---: | ---: | ---: |
| Telea | 29,9144 | 0,8567 | 7,0948 | 3,3687 |
| Navier-Stokes | 30,6131 | 0,8749 | 6,4626 | 2,9408 |

O formato em cruz apresentou vantagens quando os demais parâmetros foram mantidos na configuração inicial. Navier-Stokes obteve melhores médias de reconstrução, com a mesma máscara de detecção de Telea.

A análise unifatorial evidencia tendências locais, não garante que os melhores valores isolados componham a melhor configuração conjunta. Essa limitação motivou a próxima etapa.

### 6.5. Otimização conjunta por busca em grade

**Objetivo:** investigar a interação entre parâmetros promissores e encontrar uma configuração que preserve melhor as características da imagem.

| Parâmetro | Valores da grade |
| --- | --- |
| Kernel | 9, 17 |
| Limiar | 20, 30, 40 |
| Raio | 1, 3 |
| Formato | Retangular, cruz |
| Método | Navier-Stokes |

Foram geradas 24 combinações (2 x 3 x 2 x 2 x 1), aplicadas aos 12 casos do piloto, totalizando 288 avaliações. Navier-Stokes foi mantido fixo devido ao desempenho médio anterior; Telea foi comparado novamente na etapa de confirmação.

O ranking foi ordenado por SSIM decrescente, MAE fora dos pelos crescente e MAE na região dos pelos crescente. Esse critério prioriza a preservação estrutural; não representa uma prova de ótimo global.

| Configuração | Kernel | Limiar | Raio | Formato | PSNR | SSIM | Dice | MAE fora |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **Selecionada (ID 8)** | **9** | **40** | **1** | **Retangular** | **37,3119** | **0,9835** | **0,7097** | **0,1712** |
| ID 10 | 9 | 40 | 3 | Retangular | 37,2741 | 0,9835 | 0,7097 | 0,1837 |
| ID 21 | 17 | 40 | 1 | Cruz | 36,5550 | 0,9827 | 0,7070 | 0,1750 |
| ID 23 | 17 | 40 | 3 | Cruz | 36,6906 | 0,9826 | 0,7070 | 0,1895 |
| ID 20 | 17 | 40 | 1 | Retangular | 38,4738 | 0,9813 | 0,6795 | 0,2385 |

A configuração ID 20 apresentou o maior PSNR da grade. A ID 8 foi selecionada por apresentar o maior SSIM, o maior Dice e um erro externo reduzido, em vez de maximizar exclusivamente o PSNR.

Comparando Navier-Stokes inicial e otimizado nos mesmos 12 cenários do piloto:

| Métrica | Inicial | Otimizado |
| --- | ---: | ---: |
| PSNR (dB) | 30,6119 | 37,3119 |
| SSIM | 0,8746 | 0,9835 |
| Dice dos pelos | 0,2367 | 0,7097 |
| Jaccard dos pelos | 0,1412 | 0,5520 |
| Precisão | 14,12% | 55,94% |
| Recall | 100,00% | 97,91% |
| MAE nos pelos | 6,5138 | 5,6282 |
| MAE fora dos pelos | 2,9412 | 0,1712 |

A melhoria no piloto motivou a confirmação em imagens distintas daquelas usadas para selecionar os parâmetros.

### 6.6. E04 - Confirmação ampliada da configuração otimizada

**Objetivo:** verificar se a melhoria se mantém em novas imagens e comparar Telea e Navier-Stokes sob os mesmos parâmetros de detecção e raio.

Foram sorteadas 60 imagens de treinamento, excluindo as quatro utilizadas no piloto, com semente 123. A partir da inspeção visual, 22 imagens foram organizadas em três grupos:

| Grupo | Quantidade | Utilização |
| --- | ---: | --- |
| Aparentemente sem pelos visíveis | 8 | Avaliação sintética e preservação |
| Pelos naturais | 8 | Avaliação qualitativa |
| Outras interferências | 6 | Análise de falhas |

As oito imagens do primeiro grupo foram `ISIC_0000037`, `ISIC_0000470`, `ISIC_0014857`, `ISIC_0011151`, `ISIC_0011109`, `ISIC_0010572`, `ISIC_0015157` e `ISIC_0001140`.

Para cada uma foram gerados cenários de 5, 15 e 30 pelos com as sementes 123 e 456. Os mesmos 48 cenários foram submetidos a cinco configurações, totalizando 240 avaliações.

| Configuração | Kernel | Limiar | Raio | Formato | Método |
| --- | ---: | ---: | ---: | --- | --- |
| Sem tratamento | - | - | - | - | - |
| Telea inicial | 17 | 10 | 3 | Retangular | Telea |
| Navier-Stokes inicial | 17 | 10 | 3 | Retangular | Navier-Stokes |
| Telea otimizado | 9 | 40 | 1 | Retangular | Telea |
| Navier-Stokes otimizado | 9 | 40 | 1 | Retangular | Navier-Stokes |

As métricas foram inicialmente agregadas por imagem, considerando os seis cenários de cada configuração. Em seguida foram calculadas média e desvio-padrão entre as oito imagens, evitando tratar as simulações repetidas como imagens independentes.

#### Resultados médios

| Métrica | Sem tratamento | Telea inicial | Navier-Stokes inicial | Telea otimizado | Navier-Stokes otimizado |
| --- | ---: | ---: | ---: | ---: | ---: |
| PSNR (dB) | 20,6220 | 34,1916 | 35,0038 | 40,2220 | **40,6794** |
| SSIM | 0,8787 | 0,9165 | 0,9288 | 0,9844 | **0,9852** |
| Dice dos pelos | 0,0000 | 0,3208 | 0,3208 | 0,7039 | 0,7039 |
| Jaccard dos pelos | 0,0000 | 0,2087 | 0,2087 | 0,5465 | 0,5465 |
| Precisão | 0,00% | 20,87% | 20,87% | 56,51% | 56,51% |
| Recall | 0,00% | 100,00% | 100,00% | 95,13% | 95,13% |
| MAE nos pelos | 121,4898 | 4,2501 | **3,8553** | 5,1039 | 4,8719 |
| MAE fora dos pelos | 0,0000 | 2,0365 | 1,7450 | 0,2294 | **0,2154** |
| Tempo médio (s) | 0,0006 | 0,3523 | 0,3896 | 0,0393 | **0,0351** |

Para Navier-Stokes otimizado, o desvio-padrão entre as oito imagens foi de 7,6462 dB para PSNR, 0,0081 para SSIM, 0,0472 para Dice, 0,0536 para Jaccard, 0,1076 para recall e 0,3685 para MAE fora dos pelos. A variabilidade reforça a importância de analisar resultados individuais, não apenas médias.

![Comparação quantitativa das cinco configurações](resultados_preprocessamento/comparacao_final.png)

#### Interpretação

- Em relação ao cenário sem tratamento, Navier-Stokes otimizado elevou o PSNR médio de 20,6220 para 40,6794 dB e reduziu o MAE na região dos pelos em aproximadamente **95,99%**.
- Em relação à versão inicial do próprio Navier-Stokes, o MAE fora dos pelos caiu de 1,7450 para 0,2154, uma redução aproximada de **87,66%**.
- O Dice dos pelos aumentou de 0,3208 para 0,7039; a precisão passou de 20,87% para 56,51%, com redução de recall de 100% para 95,13%.
- O tempo médio do processamento passou de 0,3896 para 0,0351 segundo, correspondendo a aproximadamente 11,1 vezes de aceleração nas condições da execução registrada. Esse tempo não inclui aquisição, redimensionamento ou cálculo das métricas.
- A versão inicial de Navier-Stokes apresentou menor MAE na região dos pelos. A versão otimizada foi preferida por apresentar maior preservação global, menor erro externo e menor tempo, aceitando alguma perda de cobertura.

As métricas de detecção de Telea e Navier-Stokes são iguais quando os parâmetros de detecção são iguais, pois a máscara é construída antes do inpainting. A diferença de PSNR e SSIM entre as versões otimizadas é pequena; não foram realizados testes de significância estatística.

### 6.7. E05 - Preservação de imagens sem pelos inseridos

**Objetivo:** verificar se o algoritmo modifica desnecessariamente imagens que aparentemente não precisam de remoção de pelos.

As mesmas oito imagens de referência foram processadas sem inserção artificial, utilizando os quatro métodos com remoção. Foram calculados SSIM, MAE global, porcentagem da área detectada e porcentagem de pixels modificados em relação à entrada padronizada.

| Configuração | SSIM | MAE global | Área detectada | Pixels alterados |
| --- | ---: | ---: | ---: | ---: |
| Telea inicial | 0,9212 | 2,0122 | 22,9585% | 22,9243% |
| Navier-Stokes inicial | 0,9335 | 1,7287 | 22,9585% | 22,8483% |
| Telea otimizado | 0,9982 | 0,1509 | 0,2533% | 0,2532% |
| Navier-Stokes otimizado | 0,9982 | 0,1479 | 0,2533% | 0,2531% |

**Análise:** a versão otimizada do Navier-Stokes reduziu a proporção média de pixels alterados de 22,8483% para 0,2531%, mantendo SSIM de 0,9982. Isso evidencia maior preservação da entrada na amostra selecionada. Como a classificação das imagens foi visual, não há garantia de ausência absoluta de pelos naturais.

### 6.8. E06 - Avaliação qualitativa sobre pelos reais

**Objetivo:** verificar a aplicabilidade do método em imagens com interferências naturais, além das simulações.

Foram avaliadas oito imagens: `ISIC_0014969`, `ISIC_0014831`, `ISIC_0014958`, `ISIC_0011092`, `ISIC_0013918`, `ISIC_0000498`, `ISIC_0000518` e `ISIC_0015223`.

Para cada imagem foram apresentadas cinco representações: original, máscara inicial, máscara otimizada, reconstrução inicial e reconstrução otimizada.

![Avaliação sobre pelos naturais](resultados_preprocessamento/avaliacao_pelos_reais.png)

A inspeção mostra que a máscara otimizada tende a concentrar a detecção em estruturas alongadas e a reduzir a modificação de texturas da pele. Entretanto, alguns pelos finos, pouco contrastados ou sobrepostos à lesão permanecem visíveis. Em `ISIC_0000498`, por exemplo, parte de um pelo que atravessa a região pigmentada não é removida pela versão otimizada.

Essa avaliação é qualitativa porque não existem, nos arquivos utilizados, máscaras anotadas dos pelos naturais ou imagens equivalentes livres deles. Não é possível atribuir uma taxa quantitativa de remoção de pelos reais com base nos resultados sintéticos.

### 6.9. E07 - Análise de falhas e interferências

**Objetivo:** identificar condições nas quais o algoritmo apresenta limitações e relacioná-las às propriedades das operações empregadas.

Foram utilizadas seis imagens contendo outras interferências: `ISIC_0016011`, `ISIC_0016043`, `ISIC_0013378`, `ISIC_0014955`, `ISIC_0008507` e `ISIC_0014640`.

![Análise de interferências](resultados_preprocessamento/analise_interferencias.png)

| Caso observado | Limitação | Explicação teórica provável |
| --- | --- | --- |
| `ISIC_0015223` | Pelos finos permanecem visíveis | Baixo contraste pode resultar em resposta Black Hat inferior ao limiar 40 |
| `ISIC_0000498` | Detecção descontínua de pelo sobre a lesão | O contraste relativo varia entre a pele e a região pigmentada |
| `ISIC_0014958` | Remoção incompleta em região com pelos sobrepostos | Diferenças de espessura, intensidade e cruzamentos dificultam a detecção |
| `ISIC_0013378` e `ISIC_0016011` | Detecção de marcações e réguas | O Black Hat realça estruturas escuras independentemente de sua origem |
| `ISIC_0008507` | Resposta a regiões do marcador colorido | Texturas locais também podem gerar diferenças após o fechamento |
| `ISIC_0014640` | Reflexos permanecem na imagem | O método não foi projetado para remoção de reflexos luminosos |

Os piores resultados quantitativos de E04 foram identificados utilizando PSNR, MAE fora dos pelos e recall. A análise revelou que diferentes falhas podem ocorrer mesmo quando a média global é satisfatória.

| Imagem | Cenário | Resultado observado |
| --- | --- | --- |
| `ISIC_0000037` | 30 pelos, semente 456 | PSNR = 25,7341 dB; MAE fora dos pelos = 1,2122 |
| `ISIC_0001140` | 5 pelos, semente 456 | Recall = 0,6152; MAE nos pelos = 13,7856 |

Os cinco menores valores de PSNR registrados para a configuração Navier-Stokes otimizada pertencem a `ISIC_0000037`. Os cinco menores recalls pertencem a `ISIC_0001140`. Isso evidencia a dependência do desempenho em relação às características da imagem.

![Visualização dos piores casos e mapas de erro](resultados_preprocessamento/piores_casos.png)

As causas apresentadas são interpretações fundamentadas na morfologia matemática e nas características do inpainting, não testes isolados que comprovem causalidade em cada imagem.

## 7. Configuração selecionada

Com base na análise de sensibilidade, na busca em grade e na confirmação ampliada, foi selecionada a seguinte configuração para integração com a segmentação:

| Parâmetro | Inicial | Selecionado |
| --- | --- | --- |
| Maior dimensão da imagem | 1024 px | 1024 px |
| Formato do elemento estruturante | Retangular | Retangular |
| Tamanho do elemento estruturante | 17 x 17 | 9 x 9 |
| Limiar de detecção | 10 | 40 |
| Dilatação | 3 x 3, 1 iteração | 3 x 3, 1 iteração |
| Inpainting | Telea | Navier-Stokes |
| Raio | 3 | 1 |

A remoção de pelos está em `src/preprocessing.py` (`RemoveHair`); a configuração escolhida é `SELECTED_PREPROCESSING` e a inicial, `INITIAL_PREPROCESSING`. Para aplicá-la a uma imagem:

```python
from preprocessing import PREPROCESSING, Sample

imagem = cv2.imread(caminho_da_imagem)
resultado = PREPROCESSING.execute(Sample(image=imagem))  # padroniza (1024 px) e remove os pelos

imagem_preprocessada = resultado.image
mascara_pelos = resultado.hair_mask
```

A imagem resultante permanece colorida (BGR, conforme a representação do OpenCV). O notebook mostra o passo a passo (cinza, fechamento, black-hat, máscara e inpainting) com `RemoveHair.analyze`.

### Decisão sobre redução de ruído e melhoria de contraste

Filtros gaussianos, filtros de mediana, equalização de histograma e CLAHE não foram incorporados ao pipeline final. O problema investigado prioritariamente foi a detecção excessiva de estruturas e sua correção por otimização dos parâmetros. Transformações adicionais poderiam modificar detalhes ou distribuições de cor relevantes para a segmentação.

Não foi realizado um experimento comparativo específico com esses filtros. Sua exclusão é uma decisão metodológica de escopo e preservação, e não uma demonstração experimental de que tais técnicas sejam inferiores.

## 8. Limitações e integração

### 8.1. Limitações

- A avaliação sintética ampliada utilizou oito imagens de referência, selecionadas visualmente dentre imagens de treinamento. A amostra não representa necessariamente toda a diversidade da ISIC.
- As curvas sintéticas simulam pelos escuros com espessura e trajetória variáveis, mas não reproduzem integralmente translucidez, pelos claros, reflexos ou a complexidade de pelos naturais.
- Pelos naturais preexistentes, texturas e a dilatação da máscara podem influenciar a interpretação das métricas de detecção sintética.
- A confirmação ampliada utiliza imagens diferentes das do piloto, mas ainda pertence ao conjunto de treinamento oficial. Não constitui avaliação no conjunto de teste oficial nem validação externa.
- Os parâmetros foram selecionados por uma grade restrita; outras combinações, formatos e resoluções não foram exaustivamente investigados.
- A remoção é parcial em algumas imagens reais, e o inpainting não garante a recuperação do conteúdo efetivamente oculto.
- As comparações são descritivas; não foram realizados testes de significância estatística.

### 8.2. Integração com a segmentação das lesões

A etapa individual de pré-processamento fornece uma configuração fundamentada pelos experimentos. A confirmação do benefício para a tarefa principal do projeto permanece dependente da integração com os módulos de segmentação e avaliação.

O experimento integrado deverá comparar a mesma imagem padronizada em duas condições: sem remoção de pelos e com remoção de pelos utilizando a configuração selecionada. O algoritmo de segmentação e seus demais parâmetros deverão permanecer constantes, e as máscaras produzidas deverão ser comparadas às máscaras de referência da lesão por Dice e Jaccard.

A máscara de pelos é apenas um artefato intermediário de pré-processamento e não substitui a máscara da lesão. O conjunto de teste oficial deve permanecer reservado até que a configuração do pipeline completo esteja definida.

## 9. Organização dos resultados

Estrutura sugerida para publicar o notebook e os arquivos já exportados no repositório:

```text
.
├── readme_parte1.md
├── 01_Preprocessamento.ipynb
└── resultados_preprocessamento/
    ├── experimento_inicial.csv
    ├── comparacao_metodos.csv
    ├── resultados_por_densidade.csv
    ├── sensibilidade_parametros.csv
    ├── otimizacao_parametros.csv
    ├── ranking_configuracoes.csv
    ├── amostras_avaliacao.csv
    ├── avaliacao_ampliada.csv
    ├── resumo_avaliacao_final.csv
    ├── preservacao_sem_pelos.csv
    ├── configuracao_candidata.json
    ├── comparacao_final.png
    ├── avaliacao_pelos_reais.png
    ├── analise_interferencias.png
    └── piores_casos.png
```

| Arquivo | Conteúdo |
| --- | --- |
| [experimento_inicial.csv](resultados_preprocessamento/experimento_inicial.csv) | Métricas do primeiro cenário sintético |
| [comparacao_metodos.csv](resultados_preprocessamento/comparacao_metodos.csv) | 36 avaliações piloto |
| [resultados_por_densidade.csv](resultados_preprocessamento/resultados_por_densidade.csv) | Médias por quantidade de pelos e método |
| [sensibilidade_parametros.csv](resultados_preprocessamento/sensibilidade_parametros.csv) | 88 avaliações de sensibilidade |
| [otimizacao_parametros.csv](resultados_preprocessamento/otimizacao_parametros.csv) | 288 avaliações da busca em grade |
| [ranking_configuracoes.csv](resultados_preprocessamento/ranking_configuracoes.csv) | Ranking das 24 combinações |
| [amostras_avaliacao.csv](resultados_preprocessamento/amostras_avaliacao.csv) | Identificadores e grupos das 22 imagens selecionadas |
| [avaliacao_ampliada.csv](resultados_preprocessamento/avaliacao_ampliada.csv) | 240 avaliações da confirmação ampliada |
| [resumo_avaliacao_final.csv](resultados_preprocessamento/resumo_avaliacao_final.csv) | Médias e desvios-padrão entre imagens |
| [preservacao_sem_pelos.csv](resultados_preprocessamento/preservacao_sem_pelos.csv) | 32 avaliações de preservação |
| [configuracao_candidata.json](resultados_preprocessamento/configuracao_candidata.json) | Parâmetros selecionados |
| `comparacao_final.png` | Gráficos das métricas da confirmação ampliada |
| `avaliacao_pelos_reais.png` | Comparação visual em oito imagens com pelos naturais |
| `analise_interferencias.png` | Comparação visual em seis imagens com outras interferências |
| `piores_casos.png` | Reconstruções e mapas de erro dos cinco menores PSNRs |

Os ZIPs originais da ISIC não precisam ser incluídos no GitHub. O notebook permite adquiri-los a partir da pasta compartilhada ou de outra pasta configurada pelo usuário. Os gráficos de sensibilidade também estão disponíveis nas saídas do notebook, além dos dados numéricos exportados em CSV.

## 10. Conclusão

Foi implementado um pipeline clássico de pré-processamento de imagens dermatoscópicas, baseado em padronização de resolução, fechamento morfológico, Black Hat, limiarização, dilatação e inpainting.

A comparação piloto identificou um compromisso importante: a detecção excessiva de pelos pode melhorar a reconstrução das regiões cobertas e, simultaneamente, comprometer a preservação estrutural da imagem. A análise de sensibilidade e a busca em grade permitiram selecionar uma configuração mais seletiva, posteriormente avaliada em novas imagens.

Na confirmação ampliada, a configuração com Navier-Stokes, kernel retangular 9 x 9, limiar 40 e raio 1 atingiu PSNR médio de **40,6794 dB**, SSIM de **0,9852**, Dice dos pelos sintéticos de **0,7039** e recall de **95,13%**. Também reduziu o erro fora dos pelos em aproximadamente **87,66%** em relação à versão inicial do mesmo método.

O resultado mais relevante é o melhor equilíbrio observado entre remoção da interferência e preservação da imagem, e não a remoção indiscriminada de todos os pelos. A avaliação sobre imagens reais evidenciou limitações relacionadas a baixo contraste, sobreposição de estruturas e artefatos semelhantes a pelos.

A etapa de desenvolvimento e experimentação individual está concluída. A configuração escolhida está disponível para integração, sendo necessária a avaliação do impacto do pré-processamento sobre Dice e Jaccard da segmentação das lesões antes de concluir sobre sua contribuição ao pipeline completo.

## 11. Referências

1. CODELLA, N. et al. *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).* arXiv:1902.03368. Disponível em: <https://arxiv.org/abs/1902.03368>.
2. TSCHANDL, P.; ROSENDAHL, C.; KITTLER, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, v. 5, 180161, 2018. <https://doi.org/10.1038/sdata.2018.161>.
3. ISIC. *2018 Challenge - Task 1: Lesion Segmentation.* <https://challenge.isic-archive.com/landing/2018/45/>.
4. ISIC. *Challenge Datasets.* <https://challenge.isic-archive.com/data/>.
5. OpenCV. *Morphological Transformations.* <https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html>.
6. OpenCV. *Inpainting.* <https://docs.opencv.org/4.x/d7/d8b/group__photo__inpaint.html>.
7. scikit-image. *Image quality metrics.* <https://scikit-image.org/docs/stable/api/skimage.metrics.html>.
8. LEE, T. et al. DullRazor: a software approach to hair removal from images. *Computers in Biology and Medicine*, v. 27, n. 6, p. 533-543, 1997. <https://doi.org/10.1016/S0010-4825(97)00020-6>. (Remoção de pelos por fechamento morfológico e inpainting.)
9. TELEA, A. An image inpainting technique based on the fast marching method. *Journal of Graphics Tools*, v. 9, n. 1, p. 23-34, 2004. <https://doi.org/10.1080/10867651.2004.10487596>.
10. BERTALMÍO, M.; BERTOZZI, A. L.; SAPIRO, G. Navier-Stokes, fluid dynamics, and image and video inpainting. *Proceedings of the IEEE CVPR*, v. 1, p. 355-362, 2001. <https://doi.org/10.1109/CVPR.2001.990497>.
11. WANG, Z. et al. Image quality assessment: from error visibility to structural similarity. *IEEE Transactions on Image Processing*, v. 13, n. 4, p. 600-612, 2004. (SSIM.)
12. GONZALEZ, R. C.; WOODS, R. E. *Digital Image Processing*. 4. ed. Pearson, 2018. Cap. 9 (morfologia: fechamento e top-hat/black-hat).

---

Documentação da Parte 1 - Aquisição e pré-processamento das imagens. Projeto acadêmico de Processamento Digital de Imagens.
