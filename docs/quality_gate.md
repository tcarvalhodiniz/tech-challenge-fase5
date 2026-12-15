# Quality gate e registro

Este documento mostra como o modelo escolhido no treino se saiu nos pares de teste, a decisão do quality
gate e o que ficou registrado no Unity Catalog. Os notebooks `07_quality_gate` e `08_registro` fazem as
contas. O código está em `src/quality_gate.py` (critérios e decisão), `src/contrato.py` (teste do
contrato) e `src/registro.py` (versão e alias).

O modelo passou em todos os critérios e virou a versão 1 de `workspace.passos_magicos.risco_quartzo`. No
treino, a vantagem dele sobre a regra simples estava fora da margem de erro. No teste ela ficou pequena e
cabe dentro da margem.

## 1. Resultado e decisão

| Critério | Exigência | No teste | Passou |
|---|---|---|---|
| Ganho de PR-AUC sobre a regra simples | maior que 0 | 0,013 (0,570 contra 0,557) | sim |
| Recall na lista de 20% | pelo menos 50% | 67% (67 dos 100 casos) | sim |
| Recall na lista entre meninas | pelo menos 40% | 55% (24 dos 44 casos) | sim |
| Recall na lista entre meninos | pelo menos 40% | 77% (43 dos 56 casos) | sim |
| Ganho de Brier sobre a mesma chance para todos | maior que 0 | 0,033 (0,088 contra 0,121) | sim |
| Falhas no contrato | nenhuma | nenhuma em 6 casos | sim |

Promovi a versão porque ela passou nos seis critérios, e eles estavam definidos desde antes do treino. A
lista de 20% pegou a mesma parte dos casos que no treino (67%), agora em um ano que o modelo nunca viu.

O resultado não mostra que o modelo ordena os alunos melhor que a regra simples. Se a equipe quiser só uma
lista de nomes, ordenar a planilha pelo INDE chega quase ao mesmo lugar. O que o modelo acrescenta é a
chance de cada aluno, a faixa de risco e quanto cada indicador pesou, que a regra simples não tem.

Não mudei os limites depois de ver o resultado. Apertar o primeiro critério agora também seria decidir
pelo teste.

## 2. Como usei o teste

O teste são os 723 pares que saem de 2024, com 100 casos de Quartzo em 2025. O modelo aprendeu com os
pares que saem de 2022 e 2023.

Os limites entraram no repositório junto com a definição do problema, antes do treino. O motivo de cada um
está em [problema.md](problema.md). Dos pares de teste, eu só tinha olhado a quantidade, a frequência do
alvo e a distribuição das entradas.

O teste vale para um modelo só. Se eu medisse um segundo modelo depois de ver o resultado do primeiro,
passaria a escolher pelo teste. O código cuida disso de duas formas:

- o treino grava no run do modelo uma impressão digital, que é um código das chances previstas para os
  pares de treino. O quality gate calcula o código de novo e para se o modelo ou os dados mudaram;
- cada medida fica na tabela `quality_gate`, com a impressão digital e o ano do teste. Se aparecer outro
  modelo para o mesmo ano, o notebook para antes de medir. O mesmo modelo pode ser medido de novo, e o
  resultado é igual.

Por isso os outros candidatos do treino não aparecem aqui. A comparação entre eles está em
[treino.md](treino.md), feita só com os pares de treino.

## 3. O modelo e a regra simples

Entre parênteses está o intervalo de 95%.

| Grupo | Alunos | Casos | PR-AUC do modelo | PR-AUC da regra | Ganho | Recall do modelo | Recall da regra |
|---|---|---|---|---|---|---|---|
| Todos | 723 | 100 | 0,570 | 0,557 | 0,013 (−0,049 a 0,072) | 67% (57% a 75%) | 64% |
| Já estavam no treino | 474 | 70 | 0,594 | 0,588 | 0,006 (−0,056 a 0,067) | 67% (56% a 77%) | 63% |
| Novos para o modelo | 249 | 30 | 0,544 | 0,484 | 0,060 (−0,087 a 0,180) | 67% (49% a 81%) | 67% |

O modelo não depende de conhecer o aluno: a lista pega 67% dos casos entre os que estavam no treino, com
dados de anos anteriores, e entre os novos.

A diferença para o treino está na regra simples, que foi bem melhor em 2025. O INDE de 2024 disse mais
sobre o ano seguinte do que o dos outros anos: 69% dos alunos que estavam em Quartzo continuaram em
Quartzo, contra 41% nos pares de treino. Esses alunos têm o menor INDE e são os primeiros da lista da
regra. As PR-AUCs daqui também são maiores porque há mais casos (14% dos pares, contra 10% no treino),
então elas só podem ser comparadas entre si.

As duas listas lado a lado, cada uma com 145 alunos:

| Quem está | Alunos | Casos | Chegaram a Quartzo |
|---|---|---|---|
| Nas duas listas | 106 | 55 | 52% |
| Só na lista do modelo | 39 | 12 | 31% |
| Só na lista da regra simples | 39 | 9 | 23% |
| Em nenhuma | 539 | 24 | 4% |

Trocar a regra pelo modelo muda 39 nomes e pega 3 casos a mais. Uma diferença desse tamanho pode ser acaso.

## 4. O tamanho da lista

![Parte dos casos que a lista pega no teste, conforme o tamanho dela. Com 20% dos alunos, a lista do modelo pega 67% dos casos e a da regra simples, 64%](figuras/12_lista_no_teste.png)

| Lista | Alunos | Casos na lista | Casos fora | Conversas a mais | Recall | Recall da regra simples |
|---|---|---|---|---|---|---|
| 10% | 73 | 41 | 59 | 32 | 41% | 40% |
| 15% | 109 | 57 | 43 | 52 | 57% | 54% |
| **20%** | 145 | 67 | 33 | 78 | 67% | 64% |
| 25% | 181 | 74 | 26 | 107 | 74% | 73% |
| 30% | 217 | 77 | 23 | 140 | 77% | 85% |
| 40% | 290 | 88 | 12 | 202 | 88% | 89% |

Quase metade dos alunos da lista de 20% chegou a Quartzo (46%). Os outros 78 são conversas a mais.

Com 30%, a regra simples pega 8 casos a mais que o modelo. No treino era o contrário (75% contra 80%),
então não dá para dizer qual das duas é melhor em listas maiores.

## 5. A chance e as faixas de risco

![Chance prevista e parte dos alunos do teste que chegou a Quartzo em seis grupos, do menor para o maior risco. Nos 10% de maior risco, o modelo previa 49% e 56% chegaram a Quartzo](figuras/13_calibracao_no_teste.png)

| Faixa | Chance | Alunos | Chance média prevista | Chegaram a Quartzo |
|---|---|---|---|---|
| alto | 15% ou mais | 143 | 35% | 46% (38% a 54%) |
| médio | de 5% a 15% | 190 | 9% | 13% (9% a 19%) |
| baixo | menos de 5% | 390 | 2% | 2% (1% a 4%) |

As faixas separam bem os alunos, mas o nível da chance saiu baixo: o modelo previa 10,3% em média, e 13,8%
chegaram a Quartzo. O maior erro está logo abaixo do topo, no grupo de 80% a 90%: ele previa 21%, e 36%
chegaram a Quartzo.

O mesmo tinha acontecido no treino ao prever o ano seguinte (8,2% contra 10,9%). A taxa de Quartzo subiu a
cada ano (9%, 11% e 14%), e o modelo só conhece o passado. Se ela subir de novo, a chance mostrada vai
ficar outra vez abaixo do que acontece. A lista não muda com isso, porque usa só a ordem.

Não corrigi o nível agora. O ajuste usaria as respostas do teste, e não sobraria um ano novo para conferir
se ele funciona.

## 6. Onde o modelo erra

| Grupo | Casos | Chance média prevista | Chegaram a Quartzo | Recall na lista |
|---|---|---|---|---|
| Meninas | 44 | 8,4% | 11,1% | 55% (40% a 68%) |
| Meninos | 56 | 12,7% | 17,1% | 77% (64% a 86%) |
| Escola pública | 98 | 11,1% | 15,1% | 67% (58% a 76%) |
| Escola privada | 2 | 3,3% | 2,7% | 1 dos 2 casos |
| Já em Quartzo | 29 | 51,4% | 69,0% | 100% (88% a 100%) |
| Em Ágata | 44 | 21,5% | 31,7% | 73% (58% a 84%) |
| Em Ametista | 23 | 6,8% | 8,2% | 26% (13% a 46%) |
| Em Topázio | 4 | 1,5% | 1,5% | nenhum dos 4 casos |

Os 33 casos que ficaram fora da lista pareciam bem em 2024: 17 estavam em Ametista, 12 em Ágata e 4 em
Topázio, com INDE médio de 7,2. No ano seguinte o INDE deles caiu para 5,6. É o mesmo padrão do treino, e
os indicadores do ano anterior não mostram essa queda.

O outro ponto fraco é a diferença entre meninas e meninos:

| Grupo | Parte do grupo na lista | Recall com uma lista só | Recall com uma lista por grupo | Recall da regra simples |
|---|---|---|---|---|
| Meninas | 15% | 55% | 61% | 59% |
| Meninos | 26% | 77% | 66% | 68% |
| Todos | 20% | 67% | 64% | 64% |

Os meninos têm risco maior em média, e a lista única chama mais meninos do que meninas. A distância entre
os dois recalls passou de 11 pontos no treino para 22 no teste. Os intervalos ainda se cruzam, mas a
direção é a mesma nas duas medidas, e a regra simples é mais equilibrada. Se a equipe preferir dar a
mesma atenção aos dois grupos, pode montar uma lista de 20% para cada um. O recall fica em 61% e 66%, com
3 casos a menos no total.

## 7. O que ficou no Unity Catalog

| Campo | Valor |
|---|---|
| Nome | `workspace.passos_magicos.risco_quartzo` |
| Versão | 1 |
| Alias | `aprovado` |
| Modelo | regressão logística, `C` de 0,3, treinada com 1.248 pares que saem de 2022 e 2023 |
| Descrição | o resultado de cada critério no teste, com a margem de erro do ganho sobre a regra simples |
| Etiquetas | run do treino, run do quality gate, commit do código, impressão digital e versões das tabelas |
| Linhagem | `pares_alvo` e `features_alunos` |

A assinatura, com todos os campos obrigatórios:

| Sentido | Colunas | Tipo |
|---|---|---|
| Entrada | `ano`, `idade`, `fase`, `ida`, `ieg`, `ipv` | double |
| Saída | `probabilidade` | double |
| Saída | `faixa` | string |
| Saída | `contribuicao_ida`, `contribuicao_ieg`, `contribuicao_ipv`, `contribuicao_anos_atraso` | double |

Para usar a versão aprovada em um notebook:

```python
mlflow.set_registry_uri("databricks-uc")
modelo = mlflow.pyfunc.load_model("models:/workspace.passos_magicos.risco_quartzo@aprovado")
```

Depois de criar a versão, o notebook carrega o modelo do catálogo e confere a impressão digital e o
contrato. O alias só muda no fim. Se algo falhar no meio, a versão que estava em uso continua em uso.

O modelo registrado é o mesmo que foi medido. Treinar de novo com os pares de 2024 aproveitaria mais 100
casos, mas o resultado seria um modelo que ninguém mediu.

## 8. Como uma versão nova é promovida

O job `promocao` tem três tarefas em sequência:

1. `quality_gate` mede o modelo do último treino e grava a decisão;
2. `modelo_aprovado` lê a decisão;
3. `registro` só roda se a decisão for "aprovado". Se não for, nada é criado no catálogo.

Quando a PEDE de 2026 sair, os pares que saem de 2025 viram um teste novo, e os de 2024 podem entrar no
treino. O modelo novo deve ganhar também da versão em uso, além da regra simples.

## 9. Limitações

- O primeiro critério pede um ganho maior que zero, sem exigir que ele saia da margem de erro. Com 100
  casos, a margem é de uns 0,06 para cada lado. Um ganho menor que isso não se distingue do acaso.
- O teste é um ano só. Nos pares de treino o modelo ganhou da regra simples, e em 2025 os dois empataram.
  A PEDE de 2026 vai mostrar se vale manter o modelo. Se o empate continuar, a regra simples resolve com
  menos trabalho.
- O nível da chance tende a sair baixo quando a taxa de Quartzo sobe.
- O modelo aprendeu só com alunos que continuaram no programa, e o teste também só tem esses alunos.
