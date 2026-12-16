# Model card: risco de Quartzo no ano seguinte

Ficha do modelo em uso, para quem vai usar a lista ou decidir se o modelo continua. Os detalhes estão nos
documentos citados em cada seção.

| Campo | Valor |
|---|---|
| Nome | `workspace.passos_magicos.risco_quartzo`, no Unity Catalog |
| Versão em uso | 1, com o alias `aprovado`, registrada em 15/12/2026 |
| Tipo | regressão logística do scikit-learn 1.6.1, com `C` de 0,3 e sem peso de classe, dentro de um modelo pyfunc do MLflow |
| Entradas | ano da PEDE, idade, fase, IDA, IEG e IPV |
| O que o modelo usa | IDA, IEG e IPV como diferença para a média do ano, e os anos de atraso escolar |
| Saída | chance de estar em Quartzo no ano seguinte, faixa de risco e quanto cada indicador pesou |
| Onde roda | endpoint `risco-quartzo` do Model Serving, app `risco-quartzo-app` e job `monitoramento` |
| Código | este repositório; a versão 1 saiu do commit 51eaf11 |
| Responsável | Thiago Corrêa Carvalho Diniz |

## 1. Para que serve

Ajudar a equipe pedagógica da Passos Mágicos a montar a lista de acompanhamento: os 20% de alunos com maior
chance de estar na pedra Quartzo (INDE abaixo de 6) no ano seguinte. A equipe conversa primeiro com esses
alunos e decide, caso a caso, o que fazer. A definição completa está em [problema.md](problema.md).

## 2. Para que não serve

- Negar vaga ou bolsa, tirar aluno do programa ou avaliar professor.
- Explicar por que um aluno caiu. O modelo mostra quanto cada indicador pesou na chance, e isso não é causa.
- Prever quem vai sair do programa. O modelo aprendeu só com quem continuou.
- Avaliar alunos de 2026 em diante. O modelo compara os indicadores com a média do ano e só conhece as médias
  de 2022 a 2025.

## 3. Dados

- A PEDE de 2022 a 2025, do repositório público da FIAP, com os alunos já anonimizados
  ([dados.md](dados.md)).
- Cada exemplo é um par de anos seguidos do mesmo aluno. O alvo é estar em Quartzo no ano seguinte.
- Treino: 1.248 pares de 814 alunos, com origem em 2022 e 2023, e 126 casos de Quartzo.
- Teste: 723 pares com origem em 2024, e 100 casos. Foi usado uma vez, para o quality gate.
- Só entram alunos que aparecem nos dois anos do par. Quem sai do programa não tem par.

## 4. Desempenho no teste

| Medida | Modelo | Regra simples (ordenar pelo INDE) |
|---|---|---|
| Casos na lista de 20% | 67 dos 100 (67%) | 64 dos 100 (64%) |
| PR-AUC | 0,570 | 0,557 |
| Ganho de PR-AUC | 0,013, de −0,049 a 0,072 | |
| Brier | 0,088 | 0,121 com a mesma chance para todos |
| Chance média prevista e o que aconteceu | 10,3% e 13,8% | |

O modelo passou nos seis critérios do quality gate, definidos antes do treino, mas empatou com a regra
simples: o ganho de PR-AUC cabe na margem de erro. O que ele acrescenta é a chance de cada aluno e quanto cada
indicador pesou. Os números e a justificativa da promoção estão em [quality_gate.md](quality_gate.md).

## 5. Desempenho por grupo

| Grupo | Casos | Casos na lista |
|---|---|---|
| Meninas | 44 | 55% |
| Meninos | 56 | 77% |
| Escola pública | 98 | 67% |
| Em Quartzo no ano | 29 | 100% |
| Em Ágata | 44 | 73% |
| Em Ametista | 23 | 26% |
| Em Topázio | 4 | nenhum |

A lista pega menos casos entre as meninas. Com uma lista de 20% para cada grupo, o recall fica em 61% e 66%,
com 3 casos a menos no total. Os casos que ficam fora são, na maioria, alunos que pareciam bem no ano e caíram
no seguinte, o que os indicadores do ano não mostram.

## 6. Como a resposta é explicada

Para cada indicador, o modelo devolve a chance do aluno menos a chance que ele teria com aquele indicador na
média do ano (ou com 1 ano de atraso). O app mostra essas diferenças num gráfico, junto com a faixa de risco e
com o que aconteceu no teste com os alunos da mesma faixa ([app.md](app.md)).

## 7. Considerações éticas

- Os dados são de crianças e adolescentes. O modelo recebe só seis números por aluno, sem nome, e as tabelas
  ficam restritas ([monitoramento.md](monitoramento.md), seção 7).
- Uma chance alta pode virar um rótulo para o aluno. A lista serve para decidir a ordem das conversas, e a
  decisão continua com a equipe.
- A diferença entre meninas e meninos é acompanhada a cada ano, com os mesmos limites do quality gate.

## 8. Limitações

- A chance tende a sair baixa quando a taxa de Quartzo sobe, como aconteceu em 2025. A faixa e a ordem valem
  mais do que o número.
- O teste é um ano só. O empate com a regra simples pode mudar com a PEDE de 2026.
- O modelo só aprende com quem continua no programa. Na lista de 2024, feita com todos os alunos, 108 dos 211
  não aparecem no ano seguinte.
- Os casos que ficam fora da lista estavam, na maioria, em Ametista ou Ágata no ano da previsão.

## 9. Manutenção

- O job `monitoramento` acompanha os dados, a deriva e, um ano depois, o desempenho real
  ([monitoramento.md](monitoramento.md)).
- Uma versão nova passa pelos jobs `treino`, `promocao` e `publicacao`. Ela precisa passar no quality gate com
  um teste novo e ganhar também da versão em uso.
- Para voltar a uma versão anterior, basta passar o alias `aprovado` para ela e rodar o `publicacao`.
