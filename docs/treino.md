# Treino

Este documento mostra quais modelos comparei, como escolhi um deles, onde ele acerta e erra e o que
fica registrado no MLflow. O notebook `06_treino` faz as contas. O código está em `src/treino.py`
(candidatos, busca e regra de escolha), `src/diagnostico.py` (análise de erros), `src/modelo.py` (o
modelo como vai para o endpoint) e `src/experimento.py` (registro no MLflow).

Aqui só entram os pares de treino: 1.248 pares de 814 alunos, com 126 casos de Quartzo. Os pares de
teste ficam para o quality gate.

## 1. O que comparei

| Modelo | Como prevê | Combinações testadas |
|---|---|---|
| Mesma chance para todos (baseline) | dá a cada aluno a taxa de Quartzo do treino | |
| Regra simples (baseline) | ordena os alunos pelo menor INDE do ano | |
| Regressão logística | soma ponderada das quatro features | 10: `C` de 0,03 a 3, com e sem peso maior para os casos de Quartzo |
| Regressão do INDE | prevê o INDE do ano seguinte e calcula a chance de ele ficar abaixo de 6 | 3: `alpha` de 1 a 100 |
| Floresta aleatória | média de 300 árvores | 6: profundidade 3 ou 5, com pelo menos 5, 20 ou 40 alunos por folha |
| Gradient boosting | árvores pequenas em sequência | 9: profundidade de 1 a 3, com 50, 100 ou 150 árvores |
| Rede neural | uma camada escondida | 9: 4, 8 ou 16 neurônios, com `alpha` de 1 a 30 |

Os dois baselines respondem a perguntas diferentes. Dar a mesma chance a todos não ordena ninguém, mas
serve de referência para a probabilidade. A regra simples não tem probabilidade, mas ordena, e é o que
a equipe já consegue fazer com a planilha, sem modelo nenhum.

Com 126 casos, um modelo grande decora o treino. Por isso os candidatos são pequenos ou têm uma
penalidade que segura a complexidade. Todos usam as quatro features de [features.md](features.md).

## 2. Como comparei

Cada combinação passa pelas duas validações de [problema.md](problema.md): alunos que o modelo não viu
e ano seguinte (treina em 2022, avalia em 2023).

A métrica principal é a PR-AUC. Os casos são cerca de 10% dos pares, e o que importa é quem aparece no
topo da lista, que é justamente o que ela mede. As outras métricas completam a leitura:

- recall e precisão na lista de 20%, que é o resultado que a equipe vê;
- Brier, porque a equipe vai ler a chance de cada aluno, e o número precisa fazer sentido;
- risco médio previsto para o ano seguinte, que deveria ficar perto da taxa que aconteceu;
- ROC-AUC, que fica registrada para comparação com outros trabalhos e não decide nada.

Para saber se uma diferença pode ser acaso, sorteio os alunos de novo mil vezes e refaço a conta. O
intervalo de 95% é a faixa em que a diferença cai em 95% dos sorteios.

## 3. A regra de escolha

O código escolhe sozinho, com estes passos:

1. em cada tipo de modelo, fica a combinação com a maior média das duas PR-AUCs;
2. o candidato precisa ter PR-AUC maior que a da regra simples nas duas validações;
3. entre esses, seguem os que empatam com o melhor, ou seja, aqueles em que o intervalo da
   diferença passa por zero nas duas validações;
4. entre os empatados, fica o mais simples, na ordem da tabela acima.

Com 126 casos, escolher sempre o maior número seria escolher o acaso. O modelo mais simples também é
mais fácil de explicar para a equipe e de manter.

Escrevi essa regra depois de uma primeira exploração com os mesmos pares de treino, então ela não é uma
prova independente. Neste caso ela nem muda a escolha: o modelo mais simples é também o que tem a maior
média das duas PR-AUCs.

## 4. Resultado

![Ganho de PR-AUC de cada candidato sobre a regra simples nas duas validações, com intervalo de 95%. A regressão logística ganha 0,08 entre alunos que não viu e 0,11 no ano seguinte](figuras/08_ganho_sobre_a_regra.png)

Cada célula traz o valor por aluno e, depois da barra, o do ano seguinte:

| Modelo | PR-AUC | Recall na lista | Precisão na lista | Brier |
|---|---|---|---|---|
| Mesma chance para todos | 0,092 / 0,109 | | | 0,091 / 0,098 |
| Regra simples | 0,384 / 0,405 | 60% / 59% | 30% / 32% | |
| **Regressão logística** | 0,462 / 0,518 | 66% / 66% | 33% / 36% | 0,071 / 0,077 |
| Regressão do INDE | 0,452 / 0,505 | 67% / 68% | 34% / 37% | 0,071 / 0,075 |
| Floresta aleatória | 0,450 / 0,501 | 66% / 69% | 33% / 38% | 0,071 / 0,075 |
| Gradient boosting | 0,473 / 0,473 | 66% / 65% | 33% / 35% | 0,070 / 0,078 |
| Rede neural | 0,447 / 0,520 | 67% / 68% | 33% / 37% | 0,071 / 0,077 |

Os cinco candidatos têm PR-AUC maior que a da regra simples nas duas validações. Em dois deles a diferença
ainda pode ser acaso: o intervalo passa por zero na floresta aleatória e, no ano seguinte, no gradient
boosting.

Nenhum ganha da regressão logística fora da margem de erro, e o gradient boosting perde dela no ano
seguinte (−0,046, de −0,089 a −0,004). Pela regra, fica a regressão logística, com `C` de 0,3 e sem peso
maior para os casos de Quartzo. O ganho dela sobre a regra simples é de 0,078 por aluno (0,017 a 0,140) e
de 0,113 no ano seguinte (0,005 a 0,213), as duas fora da margem de erro, a segunda por pouco.

A rede neural e as árvores chegam ao mesmo patamar. Com quatro features e tão poucos casos, não sobra
um padrão mais complexo para elas aproveitarem.

O peso maior para os casos de Quartzo não ajudou a ordenar (0,451 e 0,510) e estragou a probabilidade: o
Brier passou de 0,071 para 0,155. Com ele, o modelo dá em média 35% de chance aos alunos de 2023, e só
11% deles chegaram a Quartzo.

## 5. O que pesa no modelo

![Quanto cada mudança multiplica a chance de Quartzo: 1 ponto a menos no IPV, 2,2 vezes; 1 ano a mais de atraso, 1,9; 1 ponto a menos no IDA, 1,3; 1 ponto a menos no IEG, 1,1](figuras/11_peso_das_features.png)

O IPV e os anos de atraso são os que mais pesam. O IDA pesa menos, e o IEG quase não muda a previsão
depois que os outros três entram: sem ele, a PR-AUC fica igual (diferença de 0,007 por aluno e de 0,001
no ano seguinte, as duas dentro da margem de erro). Mantive o IEG porque o conjunto de features foi
fechado antes desta etapa. Tirar uma coluna depois de ver o resultado seria mais uma escolha feita com
os mesmos 126 casos.

No gráfico, chance é a razão entre chegar e não chegar a Quartzo. Para um aluno de risco baixo, isso é
quase o mesmo que multiplicar a probabilidade. Para um aluno de risco alto, a probabilidade cresce menos.

Esses pesos mostram associação. Eles não dizem que aumentar o IPV de um aluno evitaria a queda.

A resposta do modelo traz também quanto cada feature pesou para aquele aluno. É a diferença entre a chance
dele e a chance que ele teria se aquela feature fosse a de um aluno típico, que está na média do ano nos
três indicadores e tem 1 ano de atraso. Como cada conta troca uma feature por vez, as quatro parcelas
não somam a chance total.

## 6. O tamanho da lista

![Parte dos casos que a lista pega conforme o tamanho dela. Com 20% dos alunos, a lista do modelo pega 67% dos casos e a da regra simples, 60%](figuras/09_tamanho_da_lista.png)

| Lista | Alunos | Casos na lista | Casos fora | Conversas a mais | Recall | Recall da regra simples |
|---|---|---|---|---|---|---|
| 10% | 125 | 60 | 66 | 65 | 48% | 39% |
| 15% | 188 | 78 | 48 | 110 | 62% | 52% |
| **20%** | 250 | 84 | 42 | 166 | 67% | 60% |
| 25% | 313 | 90 | 36 | 223 | 71% | 66% |
| 30% | 375 | 101 | 25 | 274 | 80% | 75% |
| 40% | 500 | 109 | 17 | 391 | 87% | 87% |

Um caso fora da lista é um aluno que chega a Quartzo sem ter recebido atenção extra. Uma conversa a mais
é tempo da equipe com um aluno que não chegaria lá. O primeiro erro é pior, mas o segundo tem
limite, porque uma lista grande demais deixa de priorizar.

Com 20%, a lista pega dois de cada três casos, e um de cada três alunos dela chega a Quartzo. Aumentar
para 30% pega mais 17 casos e custa mais 108 conversas. Diminuir para 15% libera 62 vagas e perde 6
casos. Mantenho 20% porque não conheço a capacidade da equipe. Se ela souber quantos alunos consegue
acompanhar, é só mudar o parâmetro, e a tabela mostra o que esperar.

O ganho sobre a regra simples está no topo da lista. A partir de uns 35% dos alunos, as duas pegam
quase a mesma quantidade de casos.

Aqui há uma lista para cada ano, como no uso real. Em [problema.md](problema.md), a regra simples aparece
com 61% porque a conta foi feita com os dois anos em uma lista só.

## 7. A chance e as faixas de risco

![Chance prevista e parte dos alunos que chegou a Quartzo em seis grupos, do menor para o maior risco. Nos 10% de maior risco, o modelo previa 46% e 49% chegaram a Quartzo](figuras/10_calibracao.png)

A chance prevista fica perto do que aconteceu em todos os grupos, então não precisei de nenhum ajuste
depois do treino. Para facilitar a leitura, o modelo também devolve uma faixa:

| Faixa | Chance | Alunos | Chance média prevista | Chegaram a Quartzo |
|---|---|---|---|---|
| alto | 15% ou mais | 249 | 33% | 34% (28% a 40%) |
| médio | de 5% a 15% | 332 | 9% | 9% (6% a 12%) |
| baixo | menos de 5% | 667 | 2% | 2% (1% a 3%) |

O corte de 15% separa um quinto dos alunos, o tamanho da lista, e o de 5% separa a metade de menor
risco.

Quando o modelo prevê um ano que não viu, a ordem continua boa, mas o nível sai um pouco baixo: ele deu
em média 8,2% de chance aos alunos de 2023, e 10,9% chegaram a Quartzo no ano seguinte. A lista não
depende disso, porque usa só a ordem.

## 8. Onde o modelo erra

Os 42 casos que ficam fora da lista pareciam bem no ano de origem. O INDE médio deles era 7,1, com IDA
de 6,4 e 1,4 ano de atraso. No ano seguinte, o INDE caiu 1,5 ponto e parou pouco abaixo do corte (5,6).
Os indicadores do ano anterior não mostram essa queda, e os outros candidatos deixam passar uma
quantidade parecida de casos.

| Situação | Alunos | INDE | IDA | IPV | Anos de atraso | INDE no ano seguinte |
|---|---|---|---|---|---|---|
| Caso na lista | 84 | 6,0 | 4,6 | 6,5 | 2,5 | 5,3 |
| Caso fora da lista | 42 | 7,1 | 6,4 | 7,7 | 1,4 | 5,6 |
| Na lista, sem chegar a Quartzo | 166 | 6,3 | 4,9 | 6,8 | 2,1 | 6,8 |
| Fora da lista, sem chegar a Quartzo | 956 | 7,7 | 7,2 | 8,1 | 1,0 | 7,7 |

Por grupo de alunos, com uma lista só para todos:

| Grupo | Casos | Chance média prevista | Chegaram a Quartzo | Recall na lista |
|---|---|---|---|---|
| Meninas | 56 | 8,2% | 8,5% | 61% (48% a 72%) |
| Meninos | 70 | 12,2% | 11,8% | 71% (60% a 81%) |
| Escola pública | 114 | 11,0% | 10,7% | 68% (59% a 76%) |
| Escola privada | 12 | 5,1% | 6,6% | 50% (25% a 75%) |
| Já em Quartzo | 37 | 40,7% | 41,1% | 95% (82% a 99%) |
| Em Ágata | 57 | 17,6% | 18,4% | 74% (61% a 83%) |
| Em Ametista | 30 | 5,4% | 5,4% | 23% (12% a 41%) |

A chance prevista bate com a observada entre meninas e entre meninos, e os intervalos do recall se
cruzam. O recall das meninas é menor porque o risco delas é menor em média, e a lista é uma só: 15% das
meninas entram nela, contra 26% dos meninos. Com uma lista de 20% para cada grupo, o recall ficaria em
66% e 69%. A regra simples pega 59% das meninas e 61% dos meninos, então o ganho do modelo fica quase todo
entre os meninos. O quality gate volta a medir o recall de cada grupo e exige pelo menos 40%. Na escola
privada são 12 casos, poucos para concluir alguma coisa. A tabela com as fases e os anos fica no run do
MLflow.

A maior fraqueza são os alunos em Ametista: 23 dos 42 casos perdidos são deles. A equipe não deve ler a
ausência na lista como garantia de que o aluno vai bem.

## 9. O que fica no MLflow

Cada execução do job `treino` cria um run principal no experimento `/Shared/passos-magicos/risco-quartzo`
e, dentro dele, um run por modelo.

| Onde | O que tem |
|---|---|
| Run principal, parâmetros | features, quantidade de pares e de casos, anos, semente, versões das tabelas Delta, do Python e do scikit-learn |
| Run principal, dados usados | `pares_alvo` e `features_alunos`, com a versão lida no nome, como `pares_alvo@v13` |
| Run principal, etiquetas | commit do código (`git_commit`), execução do job (`id_execucao`), modelo escolhido e o id do run dele (`run_escolhido`) |
| Run principal, artefatos | tabela da comparação, todas as combinações testadas, médias de cada ano e o gráfico da seção 4 |
| Run de cada modelo | hiperparâmetros, métricas das duas validações com o intervalo e, nos candidatos, o modelo treinado e as tabelas usadas |
| Run do escolhido | também as tabelas e os gráficos das seções 5 a 8 |

Para voltar do modelo ao treino, o caminho é: o modelo aponta para o run dele, o run aponta para o
principal, e o principal tem as versões das tabelas e o commit.

O ambiente também é fixo. Cada notebook pede a versão 4 do ambiente serverless, que traz Python 3.12 e
scikit-learn 1.6.1. Sem isso, a Databricks escolhe a versão, e dois jobs iguais podem rodar com bibliotecas
diferentes.

O modelo gravado é mais do que a regressão. Ele leva o contrato de entrada, as médias de cada ano e uma
cópia da pasta `src/`, então o endpoint roda o mesmo código do treino. A assinatura diz que ele recebe os
seis campos do contrato e devolve a chance, a faixa e quanto cada feature pesou. Uma entrada errada
volta com o motivo, como "linha 1: ida precisa ir de 0 a 10".

No fim do notebook, o modelo escolhido é carregado a partir do run e precisa prever o mesmo que o
modelo em memória para todos os pares. Ele também precisa recusar cinco entradas erradas. Se algo
falhar, o job para.

O run do escolhido guarda ainda a etiqueta `impressao_digital`, um código das chances previstas para os
pares de treino. O quality gate e o registro calculam esse código de novo. Se ele for diferente, o modelo ou
os dados mudaram, e a promoção para.

## 10. Limitações

- Comparei 37 combinações com os mesmos 126 casos. O resultado do escolhido tende a ser um pouco melhor
  aqui do que em dados novos. No teste, a vantagem sobre a regra simples ficou menor
  ([quality_gate.md](quality_gate.md)).
- A comparação mostra que nenhum candidato é melhor que a regressão logística. Ela não prova que a
  regressão logística é melhor que os outros.
- O modelo aprendeu só com alunos que continuaram no programa. A chance vale se o aluno continuar.
- A frequência de Quartzo muda de um ano para outro. Quando ela sobe, a chance prevista fica abaixo do
  que acontece, como na seção 7.
