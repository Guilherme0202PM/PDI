# Preparação para a arguição

Perguntas prováveis, com uma resposta curta e onde está a evidência. Cada integrante apresenta a sua parte, mas todos devem saber responder as perguntas gerais (seção 5).

## 1. Pré-processamento (Parte 1)

**Por que Black Hat para detectar os pelos?**
O Black Hat (fechamento − imagem) realça estruturas **escuras e mais finas que o elemento estruturante**: o fechamento as apaga e a subtração as devolve isoladas. Os pelos são finos e escuros; a lesão é escura, mas larga, e por isso sobrevive ao fechamento e não aparece no Black Hat. → [readme_parte1.md §4.4-4.5](readme_parte1.md#44-fechamento-morfológico)

**Por que Navier-Stokes e não Telea?**
No experimento com pelos sintéticos (referência conhecida), o Navier-Stokes teve PSNR maior (30,6 x 29,9 dB), SSIM maior (0,875 x 0,856) e menor erro dentro e fora dos pelos. O Navier-Stokes propaga as isofotas (linhas de mesmo nível) para dentro da região, preservando melhor a continuidade das bordas; o Telea usa uma média ponderada guiada pelo fast marching. → [readme_parte1.md §6.3](readme_parte1.md#63-e02---comparação-quantitativa-piloto)

**Por que limiar 40 e elemento 9 x 9 em vez da configuração inicial (10 e 17 x 17)?**
A configuração inicial detectava ~86 % de pixels que não eram pelos (precisão 14 %). O limiar é o parâmetro mais sensível (amplitude 0,50 no Dice dos pelos); 40 e 9 x 9 saíram da busca em grade com prioridade para a preservação da imagem. → [readme_parte1.md §6.4-6.5](readme_parte1.md#64-e03---análise-de-sensibilidade)

**Como mediram a remoção de pelos se não há máscara de pelos na ISIC?**
Inserindo pelos sintéticos em imagens sem pelos: a imagem original vira a referência para PSNR/SSIM e a máscara dos pelos inseridos vira a referência para Dice da detecção.

## 2. Segmentação (Parte 2)

**Por que o canal S?**
B, G e S têm a menor sobreposição entre os histogramas de lesão e pele (0,48, 0,54, 0,48). A melanina absorve mais nos comprimentos de onda curtos e a lesão pigmentada é mais saturada que a pele clara. No Otsu, o S teve o melhor Dice (0,794 contra 0,702 do B). → [readme_parte2.md §5](readme_parte2.md#5-espaços-de-cor)

**O que o Otsu otimiza e quando ele falha?**
Maximiza a variância entre classes ω₀ω₁(μ₀ − μ₁)². Supõe histograma bimodal: falha com lesões pequenas (um modo quase não existe), baixo contraste e quando a pele é mais saturada que a lesão (polaridade fixa). → [readme_parte2.md §11](readme_parte2.md#11-análise-de-falhas)

**Por que suavizar com σ = 8 antes do limiar?**
Reduz a variância dentro de cada região (textura, pelos residuais) e deixa o histograma mais próximo de dois modos estreitos. É a etapa que mais contribui no pipeline completo (+0,029 de Dice). → [readme_parte4.md §6](readme_parte4.md#6-contribuição-de-cada-etapa)

**O que é `FLOODFILL_FIXED_RANGE`?**
Compara cada pixel com o valor da **semente**, não com o vizinho já aceito. Sem isso, a região "escorre" por degradês suaves, pois cada passo pequeno é aceito.

**Por que o crescimento de regiões perdeu?**
Especificidade 0,75 contra 0,94: quando a semente central cai fora da lesão, ele segmenta a pele inteira. Otsu venceu em 69 de 100 imagens (Wilcoxon p = 0,0002). → [readme_parte2.md §9](readme_parte2.md#9-otsu-x-crescimento-de-regiões)

## 3. Pós-processamento (Parte 3)

**Por que abertura antes do fechamento?**
A abertura remove ruído claro pequeno (ilhas falsas); o fechamento une fragmentos e fecha reentrâncias pequenas. Na ordem inversa, o fechamento uniria o ruído à lesão.

**Por que o critério "região central"?**
Teve o maior Dice (0,824) entre as alternativas (sem seleção, maior, central evitando a borda). Evitar a borda corrigia alguns casos, mas 13 % das lesões tocam a borda e o Dice caía para 0,738. → [readme_parte3.md §5.5](readme_parte3.md#55-critério-de-seleção-da-região)

**Por que Fourier com K = 8?**
Os descritores de Fourier separam a forma por frequência; manter K harmônicos é um passa-baixas no contorno. K = 8 remove o serrilhado de pixel mas também ~73 % da energia de alta frequência da borda real — a ordenação entre lesões é preservada (ρ = 0,61). → [readme_parte3.md §7.2](readme_parte3.md#72-onde-a-suavização-apaga-irregularidade-real)

## 4. Integração e avaliação (Parte 4)

**Por que Jaccard com limiar?**
É a métrica oficial da ISIC 2018: uma segmentação com Jaccard < 0,65 seria rejeitada por um dermatologista, então conta como 0.

**O que o HD95 mede que o Dice não mede?**
Distância de contorno: uma mancha falsa longe da lesão quase não muda o Dice, mas aumenta muito o HD95. O percentil 95 evita que um único pixel isolado domine.

**Média macro x micro?**
Macro = média das métricas por imagem (cada imagem pesa igual, como na ISIC). Micro = soma dos pixels de todas as imagens (imagens grandes pesam mais). Micro mais baixo (0,745 x 0,818) mostra que as lesões grandes são as mais subsegmentadas.

**Por que Wilcoxon e não teste t?**
As diferenças de Dice por imagem não são normais (muitas perto de zero, cauda longa de falhas). O Wilcoxon pareado usa postos e não supõe normalidade. Holm corrige para as 8 comparações; Friedman + Nemenyi comparam várias configurações ao mesmo tempo.

**Vocês escolheram e avaliaram nas mesmas imagens?**
As escolhas e a análise de contribuição usam as 100 de validação. O desempenho reportado é do **teste (1.000 imagens), usado uma única vez**, sem nenhuma escolha feita nele. A diferença validação → teste é de 0,006 no Dice, dentro do IC. A contribuição é uma comparação relativa e pareada, em que o viés se cancela.

**Por que não adotaram o fechamento de 61 px que deu Dice maior?**
O ganho (0,011) foi medido na validação, só no Dice, e o fechamento grande deforma a borda que a Parte 3 mede. Mudar a configuração depois de ver o teste transformaria o teste em conjunto de ajuste.

## 5. Perguntas gerais

**Onde exatamente não há rede neural?**
Em lugar nenhum: só OpenCV (morfologia, limiar, floodFill, inpainting), NumPy, SciPy (estatística) e scikit-image (PSNR/SSIM). Nenhum modelo treinado ou pré-treinado; não há etapa de treinamento.

**Qual a principal causa de falha?**
Contraste entre lesão e pele (Spearman ρ = 0,51 com o Dice). Os piores casos são a polaridade fixa do Otsu no canal S: pele mais saturada que a lesão. → [readme_parte4.md §8](readme_parte4.md#8-análise-global-de-falhas)

**O que fariam a seguir?**
Escolher a polaridade do Otsu por imagem (o lado que menos toca a borda), sementes múltiplas ou guiadas pelo Otsu no crescimento de regiões, e decidir abertura/fechamento em validação cruzada no treino.

**Como reproduzir tudo?**
`pip install -r requirements.txt`, dados em `dados/`, `python integration.py --rerun` e `python tests.py` / `python tests_integration.py`. → [README.md](README.md#como-executar)
