# Segmentação de lesões de pele com PDI clássico

Trabalho de Processamento Digital de Imagens (PGC111, FACOM/UFU). O pipeline segmenta lesões de pele em imagens dermatoscópicas da ISIC 2018 (Task 1) só com técnicas clássicas: morfologia, limiarização, crescimento de regiões e descritores de Fourier. Não usa redes neurais nem modelos pré-treinados.

![Pipeline etapa a etapa em quatro imagens difíceis do teste](integration_results/animations/pipeline_steps_grid.gif)

## Resultados

Avaliação nas 1.000 imagens de teste da ISIC 2018, que não participaram de nenhuma escolha de parâmetro. As máscaras são comparadas no tamanho original, como na avaliação oficial.

| Métrica (média por imagem) | Validação (100) | Teste (1.000) |
| --- | ---: | ---: |
| Dice | 0,824 | **0,818** |
| Jaccard | 0,751 | **0,739** |
| Jaccard com limiar da ISIC (0 abaixo de 0,65) | 0,667 | **0,652** |
| Precisão | 0,918 | 0,918 |
| Sensibilidade | 0,801 | 0,795 |
| Imagens com Jaccard >= 0,65 | 76,0% | **75,2%** |

- A queda da validação para o teste é de 0,006 no Dice: as escolhas feitas na validação generalizam.
- O erro mais comum é segmentar menos do que a lesão (precisão 0,918 contra sensibilidade 0,795).
- Cerca de 0,16 s por imagem e nenhuma máscara vazia nas 1.000.

Melhor imagem do teste em cada condição difícil (verde: acerto, laranja: sobra, azul: falta):

![Boas detecções em condições difíceis](integration_results/examples/good_detections.png)

### O que cada etapa contribui

Dice médio na validação ligando as etapas uma a uma, a partir do pipeline sem nenhuma etapa opcional (0,763) até o pipeline completo (0,824). A suavização do canal e a seleção da região respondem pela maior parte do ganho.

![Contribuição acumulada de cada etapa](integration_results/animations/contributions_otsu.gif)

### Onde o método falha

| Categoria (teste) | Imagens | Dice médio | Perfil |
| --- | ---: | ---: | --- |
| Sucesso (Jaccard >= 0,65) | 752 | 0,927 | lesões com bom contraste |
| Subsegmentação | 148 | 0,541 | lesões grandes, muitas tocando a borda |
| Supersegmentação | 46 | 0,462 | lesões pequenas |
| Contorno impreciso | 29 | 0,637 | baixo contraste |
| Região errada | 25 | 0,041 | pele mais saturada que a lesão |

O contraste entre lesão e pele é o fator que mais pesa (Spearman 0,51 com o Dice). Os piores casos vêm da polaridade fixa do Otsu no canal S: quando a pele é mais saturada que a lesão, o limiar separa a pele.

## O pipeline

Cada etapa é um estado de uma máquina de estados (`state_machine.py`) e todas passam o mesmo contexto (`Sample`) adiante.

| Parte | Responsável | O que faz | Configuração escolhida | Detalhes |
| --- | --- | --- | --- | --- |
| 1. Pré-processamento | Guilherme | padroniza a imagem (maior lado 1024 px) e remove pelos | black-hat com elemento 9 x 9, limiar 40, inpainting Navier-Stokes (raio 1) | [readme_parte1.md](readme_parte1.md) |
| 2. Segmentação | Lucas | separa lesão e pele | Otsu no canal S, gaussiano σ = 8, sem a vinheta | [readme_parte2.md](readme_parte2.md) |
| 3. Pós-processamento | Gustavo | refina a máscara, suaviza o contorno e mede a forma | abertura e fechamento 9 x 9, preencher buracos, região central, Fourier K = 8 | [readme_parte3.md](readme_parte3.md) |
| 4. Integração e avaliação | Gabriel | junta as partes, avalia no teste e mede a contribuição de cada etapa | 256 combinações de etapas x 2 métodos, testes estatísticos | [readme_parte4.md](readme_parte4.md) |

## Como executar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Coloque em `dados/` os ZIPs (ou as pastas extraídas) da ISIC 2018 Task 1: validação e teste, com as máscaras de referência. O treinamento só é necessário para refazer os experimentos da Parte 1.

| Comando | O que faz |
| --- | --- |
| `python pipeline.py --subset teste --save-masks` | roda o pipeline no teste e grava as máscaras em `dados/pipeline_masks/` |
| `python integration.py` | refaz as figuras da Parte 4 a partir dos CSVs salvos (~30 s) |
| `python integration.py --workers 10 --rerun` | recalcula todos os experimentos da Parte 4 (~12 min) |
| `python tests.py` e `python tests_integration.py` | testes das Partes 1 a 3 e da Parte 4 |

Para usar o pipeline no seu código:

```python
import cv2
from postprocessing import full_workflow
from preprocessing import Sample

result = full_workflow().execute(Sample(image=cv2.imread("lesao.jpg")))
result.mask      # máscara da lesão (0/255)
result.contour   # contorno suavizado
result.measures  # assimetria e irregularidade da borda
```

Os notebooks `01` a `04` mostram o passo a passo e os experimentos de cada parte. Com `RERUN_EXPERIMENTS = False` (ou `RERUN = False` no 04) eles reaproveitam os resultados salvos e só refazem as figuras. No Colab, os notebooks 01, 02, 04 e o `pipeline.ipynb` baixam os dados do Drive compartilhado.

## Organização do repositório

```text
.
├── 01_Preprocessamento.ipynb       Parte 1: remoção de pelos e seus experimentos
├── 02_segmentacao.ipynb            Parte 2: canais de cor, Otsu e crescimento de regiões
├── 03_posprocessamento.ipynb       Parte 3: refinamento, contorno e medidas de forma
├── 04_integration_evaluation.ipynb Parte 4: avaliação do pipeline completo
├── pipeline.ipynb                  pipeline final nas imagens de validação ou teste
│
├── state_machine.py                motor de máquina de estados (State, StateMachine)
├── preprocessing.py                Sample, padronização e remoção de pelos
├── segmentation.py                 canais, suavização, vinheta, Otsu e crescimento de regiões
├── postprocessing.py               refinamento, suavização do contorno e medidas
├── evaluation.py                   Dice, Jaccard, matriz de confusão por pixel e HD95
├── dataset.py                      leitura dos ZIPs (local ou Drive), pares imagem/máscara e cache
├── experiment.py                   ciclo de vida dos experimentos e avaliação em lote
├── pipeline.py                     pipeline completo em lote e linha de comando
├── integration.py                  experimentos da Parte 4
├── ablation.py                     combinações liga/desliga das etapas
├── statistical_analysis.py         IC bootstrap, Wilcoxon, Holm, Friedman e Nemenyi
├── failure_analysis.py             características e categorias de falha
├── consolidation.py                junta as análises de sensibilidade das Partes 1 a 3
├── plots.py, animation.py          gráficos e animações (manim)
├── tests.py, tests_integration.py  testes
│
├── resultados_preprocessamento/    CSVs e figuras da Parte 1
├── resultados_segmentacao/         CSVs e figuras da Parte 2
├── resultados_posprocessamento/    CSVs e figuras da Parte 3
├── integration_results/            CSVs, figuras e animações da Parte 4
├── readme_parte1.md ... readme_parte4.md  metodologia e resultados de cada parte
└── dados/                          dataset e cache (fora do git)
```

## Limitações

- A seleção da região supõe a lesão perto do centro da imagem.
- A polaridade do Otsu é fixa (lesão = lado mais saturado), o que causa os casos de "região errada".
- As medidas de forma são comparadas só com as máscaras da ISIC, não com um rótulo clínico.

Próximos passos e a análise completa estão em [readme_parte4.md](readme_parte4.md#9-limitações-e-próximos-passos).

## Referências

- Material de aula: PGC111 Processamento Digital de Imagens, FACOM/UFU.
- ISIC 2018 Challenge, Task 1: Lesion Segmentation.
- Documentação do OpenCV.
