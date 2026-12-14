# Features

Este documento explica o que o modelo recebe, como cada feature é calculada, o que ficou de fora e
como confiro que nenhuma informação indevida chega ao treino. O notebook `05_features` faz as contas
e grava a tabela `features_alunos`. O código está em `src/features.py` (contrato e cálculo),
`src/selecao.py` (comparação entre conjuntos de colunas) e `src/avaliacao.py` (validações e margem de
erro).

## 1. O que o modelo recebe

São seis campos, todos do ano em que a PEDE fechou.

| Campo | Tipo | Faixa aceita | Descrição |
|---|---|---|---|
| `ano` | inteiro | 2022 a 2025 | ano da PEDE |
| `idade` | inteiro | 6 a 25 | idade que o aluno completa no ano |
| `fase` | inteiro | 0 a 7 até 2024, 0 a 10 desde 2025 | fase do aluno, com 0 para Alfa |
| `ida` | decimal | 0 a 10 | desempenho acadêmico |
| `ieg` | decimal | 0 a 10 | engajamento |
| `ipv` | decimal | 0 a 10 | ponto de virada |

O ano não é uma feature. Ele diz ao modelo qual escala de fases vale e com que média comparar os
indicadores do aluno (seção 2). O contrato para em 2025 por causa dessa média: quando sair a PEDE de
2026, a média do ano novo entra com um novo treino.

A idade é o ano da PEDE menos o ano de nascimento. A planilha conta de dois jeitos: em 2022 ela traz
esse mesmo número, e de 2023 em diante traz a idade perto de novembro, o que deixa cerca de 15% dos
alunos com um ano a menos. Com uma conta só, os quatro anos ficam comparáveis, e quem preencher o
campo no app sabe exatamente o que informar.

Nenhum dos seis campos está vazio entre os alunos que podem receber previsão, em nenhum dos anos. Por
isso não preencho valor que falta: se um campo vier vazio, a entrada é recusada, e a mensagem diz o
que corrigir. A função `problemas` também recusa número fora da faixa, fase que não existe na escala
do ano e idade que não combina com a fase (mais de 5 anos adiantado ou mais de 8 atrasado; na base, o
atraso vai de −3 a 5,5). O endpoint vai usar essa mesma função.

## 2. As quatro features

| Feature | Como é calculada |
|---|---|
| `ida`, `ieg`, `ipv` | valor do ano, com uma casa decimal, menos a média do ano |
| `anos_atraso` | idade que o aluno completa no ano menos a idade esperada para a fase |

Não há coluna de texto para codificar. A padronização (média e desvio) fica dentro do pipeline de
cada modelo e é aprendida só com a parte de treino.

### Por que desconto a média do ano

A régua dos indicadores muda de um ano para outro, como mostra a
[análise exploratória](analise_exploratoria.md). Estas são as médias dos alunos que podem receber
previsão:

| Ano | IDA | IEG | IPV |
|---|---|---|---|
| 2022 | 6,1 | 7,9 | 7,3 |
| 2023 | 6,7 | 8,7 | 8,0 |
| 2024 | 6,4 | 8,1 | 7,4 |
| 2025 | 5,9 | 8,6 | 7,4 |

Um modelo que aprende com as notas de 2022 acha que a turma de 2023 inteira melhorou e prevê um risco
baixo demais. Na tabela, o modelo treina em 2022 e prevê 2023, ano em que 10,9% dos alunos chegaram a
Quartzo no ano seguinte:

| Como o indicador entra | Modelo | Risco médio previsto | Brier | PR-AUC |
|---|---|---|---|---|
| valor do ano | regressão logística | 4,8% | 0,085 | 0,518 |
| valor do ano | árvores | 5,0% | 0,087 | 0,405 |
| diferença para a média do ano | regressão logística | 8,2% | 0,077 | 0,518 |
| diferença para a média do ano | árvores | 8,7% | 0,076 | 0,481 |

Com a diferença, o nível do risco chega mais perto do que aconteceu, e as árvores passam a ordenar bem
melhor. A ordem da regressão logística não muda, porque descontar um número igual de todos os alunos do
ano não troca ninguém de lugar.

A tabela `features_alunos` guarda o valor original. Quem desconta a média é o modelo, que leva as quatro
linhas da tabela acima junto com ele. Por isso o endpoint faz a mesma conta com um aluno só.

### Como calculo os anos de atraso

A idade esperada em cada fase é esta:

| Fase | Até 2024 | Desde 2025 |
|---|---|---|
| Alfa | 7,5 | 7,5 |
| 1 | 9 | 8 |
| 2 | 10,5 | 9 |
| 3 | 12,5 | 10 |
| 4 | 14 | 11 |
| 5 | 15 | 12 |
| 6 | 16 | 13 |
| 7 | 17 | 14 |
| 8 | | 15 |
| 9 | | 16 |
| 10 | | 17 |

Até 2024, é a idade que a planilha usa para definir a fase ideal em 2022 e 2023: 7 e 8 anos na Alfa, 9
na fase 1, 10 e 11 na fase 2, e assim por diante. Quando a fase cobre duas idades, vale a média. Desde
2025, da fase 1 em diante, cada fase é um ano escolar, e a idade esperada é o ano escolar mais 5, como
no exemplo do documento da PEDE 2025 (12 anos na fase 5, que é o 7º ano). A Alfa fica com o mesmo valor
nas duas escalas, porque a base não tem aluno com menos de 7 anos.

Nos pares de treino, a taxa de Quartzo no ano seguinte cresce com o atraso:

| Anos de atraso | Pares | Em Quartzo no ano seguinte |
|---|---|---|
| até 0,5 | 440 | 4% |
| 1 a 1,5 | 430 | 6% |
| 2 a 2,5 | 269 | 18% |
| 3 ou mais | 109 | 30% |

### Por que não uso a defasagem da planilha

A defasagem conta fases, e o tamanho da fase mudou. Até 2024, uma fase pode cobrir dois anos
escolares; desde 2025, quase todas cobrem um só. A mesma defasagem de −2 quer dizer coisas diferentes nas
duas escalas. Em anos, a medida é uma só: o 9º ano é a fase 4 até 2024 e a fase 7 desde 2025, e nas
duas a idade esperada é 14. Assim o modelo treinado com as abas até 2024 pode ser usado com os dados
de 2025 sem converter fases.

Os anos de atraso também informam mais. No lugar da defasagem, eles levam a PR-AUC de 0,428 para 0,456
na validação por aluno, fora da margem de erro, e de 0,465 para 0,500 na do ano seguinte, onde a
diferença ainda pode ser acaso (seção 4).

Por fim, a conta não herda erros da planilha. Em 2025, um aluno de 8 anos na fase 1 aparece com fase
ideal 9 e defasagem −8; pela idade e pela fase, o atraso dele é zero.

## 3. O que ficou de fora

| Coluna | Motivo |
|---|---|
| INDE | é uma soma ponderada dos outros indicadores, e o resultado é o mesmo com ou sem ele. Continua na tabela como referência, porque é a regra simples que o modelo precisa superar |
| Defasagem, fase ideal e IAN | a defasagem foi trocada pelos anos de atraso, e o IAN é calculado a partir dela (10, 5 ou 2,5) |
| Fase | já entra no cálculo da idade esperada. Como coluna separada, não melhora o resultado |
| IPS | mudou de escala em 2023 e entrega o ano de origem (seção 5) |
| IAA | em 2023, 20% dos alunos têm zero, provavelmente porque não responderam. Mesmo com uma coluna que marca o zero, o resultado não melhora |
| IPP | não existe na aba de 2022 |
| Notas de matemática e português | o IDA já é a média delas, com a de inglês quando existe. Com as notas separadas, o resultado piora um pouco |
| Nota de inglês | falta em 60% a 73% dos pares |
| Tempo no programa | não muda o resultado, e o ano de ingresso foi cortado em 2021 nas abas de 2024 e 2025 |
| Número de avaliações | depende de como a PEDE foi feita em cada ano |
| INDE e pedra do ano anterior | não existem nos pares que saem de 2022 e faltam em 35% dos que saem de 2023 |
| Gênero e tipo de escola | não melhoram o resultado. Ficam na tabela só para conferir se o modelo erra mais com algum grupo |

## 4. Comparação entre conjuntos de colunas

Cada conjunto passou pelas duas validações de [problema.md](problema.md), com uma regressão logística
e um modelo de árvores, e a tabela traz a média dos dois. Assim a escolha das colunas não depende de
um tipo de modelo. A comparação entre modelos está em [treino.md](treino.md). Só entram os pares de
treino. As outras notas e indicadores testados também entram como diferença para a média do ano.

| Conjunto | PR-AUC por aluno | Recall por aluno | PR-AUC no ano seguinte | Recall no ano seguinte |
|---|---|---|---|---|
| Regra simples: menor INDE | 0,384 | 60,5% | 0,405 | 59,5% |
| Só IDA, IEG e IPV | 0,342 | 58,8% | 0,338 | 50,7% |
| IDA, IEG, IPV e defasagem da planilha | 0,393 | 60,0% | 0,403 | 56,1% |
| IDA, IEG, IPV e anos de atraso (escolhido) | 0,429 | 63,5% | 0,462 | 60,1% |

Depois acrescentei uma informação de cada vez ao conjunto escolhido. A diferença de PR-AUC vem com o
intervalo de 95%, calculado sorteando os alunos de novo mil vezes:

| Com mais esta coluna | Diferença por aluno | Diferença no ano seguinte |
|---|---|---|
| Fase | −0,003 (−0,010 a 0,004) | −0,028 (−0,060 a 0,004) |
| Notas de matemática e português | −0,011 (−0,023 a 0,000) | −0,017 (−0,041 a 0,006) |
| IAA | −0,008 (−0,028 a 0,013) | −0,008 (−0,037 a 0,021) |
| Tempo no programa | −0,002 (−0,008 a 0,005) | −0,003 (−0,018 a 0,014) |
| INDE | −0,007 (−0,033 a 0,018) | −0,014 (−0,045 a 0,017) |
| IPS | +0,009 (−0,022 a 0,040) | −0,052 (−0,109 a 0,007) |
| IPS pela posição no ano | +0,014 (−0,011 a 0,040) | +0,001 (−0,029 a 0,030) |
| Gênero e tipo de escola | −0,006 (−0,010 a −0,001) | −0,022 (−0,038 a −0,007) |

Nenhuma coluna a mais melhora o resultado fora da margem de erro. Fiquei com o conjunto menor, que
pede menos dados a quem usa o app e é mais fácil de explicar.

O atraso é indispensável. Sem ele, a PR-AUC cai 0,080 por aluno (0,030 a 0,127) e 0,112 no ano seguinte
(0,041 a 0,171), e o modelo fica pior que a regra simples. Com a defasagem da planilha no lugar dele, a
queda é de 0,028 (0,003 a 0,055) e 0,034 (−0,008 a 0,074).

A vantagem sobre a regra simples é de 0,072 por aluno (0,010 a 0,137) e de 0,095 no ano seguinte
(−0,007 a 0,189). A segunda ainda encosta em zero. Esses números são a média de dois modelos sem ajuste
nenhum. A comparação com a regra volta em [treino.md](treino.md), com os modelos candidatos, e no teste
do quality gate.

## 5. O IPS entrega o ano de origem

Uma coluna pode atrapalhar mesmo sem ter nada do futuro. O IPS sozinho permite acertar de que ano veio
o par com AUC de 0,95 (0,5 seria acaso), por dois motivos: a mesma nota aparece com decimais
diferentes em cada aba (7,5 em 2022, 7,52 em 2023 e 7,51 em 2024), e 2023 tem muitas notas baixas.
Descontar a média do ano não resolve, porque o que muda no IPS é o formato da distribuição.

Com essa pista, o modelo aprende a taxa de Quartzo de cada ano do treino. Ele melhora um pouco quando
é avaliado em alunos dos mesmos anos (+0,005) e piora no ano seguinte (−0,030), que é a situação do uso
real. As duas diferenças ainda cabem na margem de erro, mas vão na direção esperada para uma coluna que
reconhece o ano. Trocar a nota pela posição do aluno dentro do ano também não traz ganho claro, e essa
conta precisaria de todos os alunos do ano, enquanto o endpoint recebe um por vez.

Por causa disso, tomei três cuidados com as outras colunas:

- IDA, IEG e IPV entram com uma casa decimal, para as decimais de cada aba não servirem de pista;
- na validação por aluno, a PR-AUC é medida dentro de cada ano e depois vem a média, para o modelo não
  ganhar pontos só por reconhecer o ano;
- o job para se alguma feature, sozinha, acertar o ano com AUC acima de 0,90. A maior entre as quatro
  é a do IEG, com 0,61.

## 6. Como confiro que não há vazamento

| Risco | Proteção | Conferência |
|---|---|---|
| Usar dado do ano seguinte | a tabela sai da `pede_prepared`, e o alvo fica em outra tabela | apago os anos seguintes, refaço cada ano e comparo linha a linha |
| Usar informação dos outros alunos | cada linha da tabela é calculada só com os valores dela | calculo um aluno por vez e comparo com a tabela |
| Aprender média ou desvio com a validação | essas contas ficam no pipeline do modelo | teste automático confere quais alunos cada modelo viu |
| Ter o mesmo aluno no treino e na validação | a divisão é feita por aluno | teste automático |
| Ter uma feature que já é a resposta | | o job para se alguma feature, sozinha, separar o alvo com AUC acima de 0,95. A maior é a do IPV, com 0,79 |
| Reconhecer o ano em vez do risco | os três cuidados da seção 5 | AUC do ano de cada coluna |
| Escolher colunas olhando o teste | a comparação só aceita os pares de treino | `src/validacao.py` para com erro se receber um par de teste |

A média do ano é a única conta que junta alunos. Ela não usa o alvo nem dados do ano seguinte, e no
momento da previsão já é conhecida, porque a PEDE do ano fechou.

As conferências do notebook precisam dar zero antes da gravação. Nos testes do projeto, coloco
vazamentos de propósito (uma coluna do ano seguinte, uma média calculada com a base toda, um indicador
trocado pelo do ano seguinte) para garantir que elas acusam.

## 7. A tabela `features_alunos`

Uma linha por aluno e ano, para todos que podem receber previsão: 860 em 2022, 931 em 2023, 1.054 em
2024 e 1.031 em 2025. As linhas de 2025 são as da previsão para 2026. O aluno repetido na aba de 2025
(RA-325 e RA-536) entra uma vez.

A chave é `id_aluno` e `ano`, declarada como chave primária no Unity Catalog. O alvo não fica nesta
tabela. O treino e o teste juntam a `pares_alvo` com ela pela chave.

| Coluna | Tipo | Descrição |
|---|---|---|
| `id_aluno` | STRING | Aluno, com o mesmo id da `pares_alvo` |
| `ano` | INT | Ano da PEDE de onde saem os valores |
| `idade` | INT | Entrada: idade que o aluno completa no ano |
| `fase` | INT | Entrada: fase do aluno na escala do ano |
| `ida` | DOUBLE | Entrada: desempenho acadêmico, com uma casa. O modelo desconta a média do ano |
| `ieg` | DOUBLE | Entrada: engajamento, com uma casa. O modelo desconta a média do ano |
| `ipv` | DOUBLE | Entrada: ponto de virada, com uma casa. O modelo desconta a média do ano |
| `anos_atraso` | DOUBLE | Feature: idade menos a idade esperada para a fase. Negativo é adiantado |
| `inde` | DOUBLE | Referência, fora do modelo: usado na regra simples |
| `pedra` | STRING | Referência, fora do modelo |
| `genero` | STRING | Conferência por grupo, fora do modelo |
| `tipo_escola` | STRING | Conferência por grupo, fora do modelo |
| `_linha` | INT | Linha do aluno na aba do ano |

## 8. Limitações

- Comparei muitos conjuntos de colunas com os mesmos 126 casos. O resultado do escolhido tende a ser
  um pouco melhor aqui do que será no teste.
- Descontar a média supõe que, quando a turma inteira sobe ou desce, foi a régua que mudou. Se todos os
  alunos piorarem de verdade em um ano, o modelo continua comparando cada um com a turma e não percebe
  a piora geral.
- O atraso não diz o motivo. O aluno pode ter repetido de ano, entrado mais tarde na escola ou sido
  colocado em uma fase anterior por outra razão, e a base não traz essa informação.
- Em 2025, 93% dos valores de `anos_atraso` são inteiros, porque quase todas as fases passaram a cobrir
  um ano escolar só. Até 2024, menos da metade era. As médias são próximas (1,14 em 2024 e 1,43 em
  2025), mas um teste de mudança com faixas estreitas acusa diferença. O monitoramento vai usar faixas
  de um ano.
