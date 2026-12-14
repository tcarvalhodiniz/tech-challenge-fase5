# Análise exploratória

Este documento reúne o que os dados mostraram antes do treino e o que cada achado muda no projeto.
As figuras e os testes são gerados pelo notebook `04_analise_exploratoria`, com o código de
`src/analise.py` e `src/graficos.py`.

Tudo que relaciona indicadores e alvo usa só os pares de treino (que saem de 2022 e de 2023). Do
teste, olhei a quantidade de pares, a frequência do alvo e a distribuição das entradas. Os termos
"par", "origem" e "destino" estão explicados em [problema.md](problema.md).

## 1. Quem sai do programa

![Barras com a parte dos alunos de cada pedra que não aparece no ano seguinte: Quartzo 56%, Ágata 37%, Ametista 23% e Topázio 15%](figuras/01_saida_por_pedra.png)

Dos alunos com INDE, 30% não aparecem na aba de 2023, 26% na de 2024 e 29% na de 2025. A saída é
maior nas pedras mais baixas: 56% de quem está em Quartzo não está na base no ano seguinte, contra
15% de quem está em Topázio. A planilha não diz por que cada aluno saiu.

Isso muda a leitura do modelo. Ele aprende só com quem ficou, então o resultado é a chance de Quartzo
se o aluno continuar no programa. Um aluno em Quartzo tem dois riscos, o de continuar lá e o de sair,
e o modelo só enxerga o primeiro.

## 2. De onde vêm os casos

![Matriz com a pedra do ano nas linhas e a do ano seguinte nas colunas. Na coluna Quartzo: 41% de quem estava em Quartzo, 18% de Ágata, 5% de Ametista e 1% de Topázio](figuras/02_transicao_de_pedras.png)

Quem está em Quartzo tem o maior risco: 41% continuam lá no ano seguinte. Mesmo assim, dos 126 casos
do treino, só 37 vêm desse grupo. Os outros 89 (71%) estavam em Ágata, Ametista ou Topázio. Se a
equipe acompanhasse apenas quem já está em Quartzo, deixaria de ver a maior parte dos casos, e é aí
que uma previsão ajuda.

Entre os que chegam a Quartzo, a queda mediana é de 1,09 ponto no INDE, e 37% terminam o ano entre
5,7 e 6, perto do corte.

## 3. O INDE de um ano para o outro

![Dispersão do INDE do ano contra o INDE do ano seguinte, com a reta de regressão e a linha do corte de Quartzo em 6](figuras/03_inde_do_ano_seguinte.png)

Uma regressão linear simples com o INDE do ano explica 42% da variação do INDE do ano seguinte, e o
erro típico é de 0,75 ponto. O resultado é parecido nos dois anos de origem (43% em 2022 e 42% em
2023). A relação é clara, mas sobra muita variação: alunos com INDE perto de 8 também chegam a
Quartzo.

O INDE do ano já é uma boa referência sozinho, e o modelo precisa fazer melhor do que ordenar os
alunos por ele.

| Pares que saem de | Casos | PR-AUC da regra simples | Recall na lista de 20% | Precisão na lista |
|---|---|---|---|---|
| 2022 | 52 de 570 | 0,363 | 61,5% | 28,1% |
| 2023 | 74 de 678 | 0,405 | 59,5% | 32,4% |
| 2022 e 2023 | 126 de 1.248 | 0,360 | 61,1% | 30,8% |

## 4. Quais indicadores ajudam a prever

![AUC de cada indicador em 2022 e 2023. INDE, IPV e IDA ficam perto ou acima de 0,73 nos dois anos; IPS e IAA são os mais baixos](figuras/04_separacao_dos_indicadores.png)

A medida é a chance de um aluno que chega a Quartzo ter valor menor que o de um aluno que não chega.
Em 0,5 o indicador não separa nada. INDE, IPV, IDA e IEG passam de 0,72 nos dois anos. O teste de
Mann-Whitney, com correção de Holm para vários testes, confirma a diferença em todos os indicadores,
menos no IAA de 2023 (p = 0,14). O IPS de 2023 fica perto do limite (p ajustado de 0,015).

IAA e IPS são os mais fracos e também os que mais mudam de um ano para o outro, o que se explica na
seção 6.

## 5. Diferenças entre grupos

![Taxa de Quartzo no ano seguinte por defasagem, fase, gênero, escola e tempo no programa, com intervalos de 95%](figuras/05_taxa_por_grupo.png)

A defasagem é a característica com a diferença mais clara. Entre os alunos 2 anos ou mais atrás da
fase ideal, 24% chegam a Quartzo, contra 10% de quem está 1 ano atrás e 4% de quem está na fase ideal
ou à frente. O teste do qui-quadrado confirma a associação nos dois anos (p ajustado de 0,0015 em
2022 e menor que 0,001 em 2023).

Na fase, a diferença aparece em 2022 (p ajustado de 0,0085) e some em 2023, então não dá para contar
com ela. Meninos têm taxa maior que meninas (12% e 9%), e alunos de escola pública, maior que os de
escola privada (11% e 7%), mas os intervalos se sobrepõem, e o teste não encontra diferença em nenhum
dos anos. O tempo no programa também não mostra diferença.

Gênero e tipo de escola não vão entrar no modelo. Eles ficam na tabela para conferir se o modelo erra
mais com algum dos grupos.

## 6. O que muda de um ano para outro

![Distribuição de IPS e IAA por ano. Em 2023, 28% dos alunos têm IPS abaixo de 3 e 20% têm IAA igual a zero, bem mais que nos outros anos](figuras/06_mudanca_de_escala.png)

Dois indicadores se comportam de outro jeito em 2023:

- no IPS, 28% dos alunos têm nota abaixo de 3, contra no máximo 5,5% nos outros anos, e a mediana cai
  de 7,5 para 5,0;
- no IAA, 20% dos alunos têm zero, contra no máximo 4,5% nos outros anos. Como o IAA é a autoavaliação
  do aluno, o mais provável é que o zero seja de quem não respondeu.

O PSI mede quanto a distribuição mudou em relação ao primeiro ano em que o indicador existe. Até 0,1
ela é estável, de 0,1 a 0,25 pede atenção e acima de 0,25 mudou.

| Indicador | 2023 | 2024 | 2025 |
|---|---|---|---|
| IAN | 0,06 | 0,16 | 0,06 |
| IDA | 0,17 | 0,05 | 0,08 |
| IEG | 0,40 | 0,11 | 0,33 |
| IAA | 0,18 | 0,10 | 0,30 |
| IPS | 0,97 | 0,14 | 0,76 |
| IPP | | 0,05 | 0,19 |
| IPV | 0,61 | 0,03 | 0,27 |
| INDE | 0,13 | 0,17 | 0,21 |

A aba de 2023 é a que mais se afasta de 2022, e a de 2024 volta a ficar parecida com ela. Entre os
pares de treino e os de teste, as maiores diferenças estão em IPS (0,49), nota de matemática (0,31) e
IAA (0,29). Nos outros indicadores e no INDE, o PSI fica entre 0,08 e 0,11. O monitoramento do
Passo 9 vai usar a mesma medida, porque nesta base a escala de um indicador pode mudar de um ano para
outro sem aviso.

## 7. Perfis de alunos

![Três perfis com a posição média em seis indicadores, o número de alunos e a taxa de Quartzo no ano seguinte: 22% no perfil de desempenho e engajamento baixos e 2% nos outros dois](figuras/07_perfis_de_alunos.png)

Agrupei os alunos com k-means pela posição que cada um ocupa no próprio ano em seis indicadores, sem
usar o alvo. Fiquei com três grupos porque a leitura é direta: um perfil tem desempenho, engajamento
e IPV baixos, e os outros dois vão bem, um na fase ideal e outro atrás dela. A separação entre eles é
fraca (silhueta de 0,20, e de 0,22 no melhor caso, com dois grupos), então uso os perfis para
descrever os alunos, sem tratar as fronteiras como exatas. A partir de quatro grupos, a divisão já
muda com a versão do scikit-learn, sinal de que não há mais grupos bem definidos para separar.

O primeiro perfil reúne 41% dos alunos e 87% dos casos de Quartzo. Dentro dele a defasagem pesa: 11%
chegam a Quartzo entre os que estão na fase ideal, 19% entre os que estão 1 ano atrás e 35% entre os
que estão 2 anos ou mais. Nos alunos com bons indicadores, estar atrás da fase ideal quase não muda a
taxa, que é de 2% nos dois perfis.

O perfil ajuda a entender o problema, mas é amplo demais para montar a lista. Ele tem o dobro do
tamanho da lista de 20%, e 78% dos alunos dele não chegam a Quartzo.

## 8. O que isso define para as próximas etapas

| O que os dados mostraram | Decisão |
|---|---|
| IPV, IDA e IEG separam bem nos dois anos, mas a régua deles muda | são três das quatro features, e entram como diferença para a média do ano |
| O INDE também separa bem, mas é uma soma ponderada dos outros indicadores | fica como regra de referência, fora do modelo |
| A defasagem é a característica com a diferença mais clara | entra medida em anos de atraso, porque a escala de fases mudou em 2025 |
| O IPP não existe na aba de 2022 | fica fora das entradas |
| A nota de inglês falta em 60% a 73% dos pares | fica fora |
| O INDE do ano anterior não existe nos pares que saem de 2022 e falta em 35% dos outros | fica fora |
| O IAA tem muitos zeros em 2023 | testei com uma coluna que marca o zero como "não respondeu". Não melhorou o resultado e ficou fora |
| O IPS de 2023 está em outra escala | testei e ficou fora: entrega o ano de origem e não ajuda a prever o ano seguinte |
| O ano de ingresso foi cortado em 2021 nas abas de 2024 e 2025 | testei o tempo no programa, limitado a 3 anos. Não mudou o resultado e ficou fora |
| O número de avaliações é 6 para todos em 2025 e vai de 2 a 4 em 2022 e 2023 | fica fora, porque depende de como a PEDE foi feita em cada ano |
| Gênero e tipo de escola não mostram diferença clara | ficam fora das entradas e servem para conferir os erros por grupo |
| A maioria dos casos não estava em Quartzo | a lista cobre todas as pedras |
| A regra simples pega 61% dos casos | é a referência que o modelo precisa superar |

Os testes que levaram às quatro features estão em [features.md](features.md).
