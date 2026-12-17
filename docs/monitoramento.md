# Monitoramento e governança

Este documento diz o que é acompanhado depois do deploy, com que limites, o que fazer quando um sinal
aparece, quem acessa o quê e os cuidados com os dados dos alunos. O job `monitoramento` faz as contas, com
os notebooks `11_inferencia_lote` e `12_monitoramento`. O código está em `src/monitoramento.py`, e os limites,
em `MONITORAMENTO` e `CRITERIOS` de `src/config.py`.

No primeiro monitoramento, em 16/12/2026, nenhum sinal chegou ao alerta. Quatro pedem atenção: o IPV mudou
em 2024 e em 2025, o atraso escolar mudou em 2025, e em 2024 o ganho do modelo sobre a regra simples coube
na margem de erro. O desempenho em 2025 depende da PEDE de 2026.

## 1. O que fica registrado

O uso principal do modelo é a lista anual de acompanhamento. A primeira tarefa do job chama o endpoint com
todos os alunos de cada ano que ainda não tem previsão da versão em uso e grava a tabela `inferencias`: uma
linha por aluno e ano, com as seis entradas, a resposta do modelo, a marca da lista de 20%, a versão, o
endpoint, a execução e a hora. Quem não segue o contrato não vai ao modelo e fica na tabela com o motivo.

Os anos do treino ficam de fora, porque o modelo já viu esses alunos. Na primeira vez entraram 2024, cujo
resultado em 2025 já é conhecido, e 2025, que é a lista para 2026:

| Ano | Alunos | Recusados | Na lista | Chance média | Risco alto | Risco médio | Risco baixo | Menor chance na lista |
|---|---|---|---|---|---|---|---|---|
| 2024 | 1.054 | 0 | 211 | 12,9% | 271 | 267 | 516 | 21,0% |
| 2025 | 1.031 | 0 | 207 | 16,5% | 319 | 232 | 480 | 29,1% |

O que não fica registrado:

- As consultas feitas pelo app. O app só tem permissão para consultar o endpoint, e não para gravar tabelas.
- As chamadas ao endpoint. A Free Edition não aceita a tabela de inferência do AI Gateway nesse tipo de
  endpoint ("Inference table is not currently supported for this endpoint type in this workspace"), e as
  tabelas de sistema de uso e de cobrança ainda não estão liberadas no workspace. Num workspace pago, o
  primeiro passo seria ligar a tabela de inferência do endpoint, que guarda cada pedido e cada resposta.

## 2. Os sinais

| Tipo | Sinal | Como é medido | Atenção | Alerta | Quando |
|---|---|---|---|---|---|
| Dados | Parte recusada pelo contrato | alunos do ano que o contrato recusaria | 1% | 5% | ano novo da PEDE |
| Deriva | PSI do IDA, do IEG e do IPV | escala de 0 a 10, em faixas de 1 ponto | 0,10 | 0,25 | ano novo da PEDE |
| Deriva | PSI do atraso escolar | anos completos: adiantado, 0, 1, 2 e 3 ou mais | 0,10 | 0,25 | ano novo da PEDE |
| Deriva | PSI da chance prevista | as três faixas de risco | 0,10 | 0,25 | ano novo da PEDE |
| Desempenho | Critérios do quality gate | os mesmos limites, nos pares do ano | ganho de PR-AUC dentro da margem de erro | abaixo do limite | um ano depois |
| Desempenho | Chegaram a Quartzo menos a chance média prevista | diferença em pontos percentuais | 5 pontos | 10 pontos | um ano depois |
| Desempenho | Casos na lista feita com todos os alunos | casos que estavam na lista do ano | | abaixo de 50% | um ano depois |
| Operação | Endpoint pronto e com a versão aprovada | estado do endpoint e alias `aprovado` | | fora do ar ou versão errada | cada execução |
| Operação | App ligado | estado do app | desligado | | cada execução |

A referência da deriva são todos os alunos de 2022 e 2023, os anos do treino, com a chance que o endpoint dá
para eles. São todos os alunos, e não só os pares do treino, porque a lista de cada ano também é feita com
todos. O PSI segue a regra usual: abaixo de 0,10, a distribuição é estável; de 0,25 em diante, mudou.

Duas escolhas evitam alarme falso:

- Os indicadores entram na escala de 0 a 10, e não centrados na média do ano, como o modelo usa. Muitos
  alunos têm IEG 10, e o teto vira um valor centrado diferente a cada ano. Com faixas por decil, o PSI do IEG
  centrado dava 0,19 em 2024, enquanto o do IEG na escala de 0 a 10 dava 0,07.
- O atraso fica em anos completos. Desde 2025, a escala de fases deixa quase todo atraso inteiro, e faixas de
  meio ano mediriam a troca de escala, e não os alunos.

O limite de 5 pontos para a chance foi escolhido acima da diferença do teste (3,5 pontos), que já é conhecida
e está explicada em [quality_gate.md](quality_gate.md), seção 5.

## 3. O primeiro monitoramento

![PSI de cada variável em 2024 e em 2025, contra os anos do treino. Em 2025, o IPV (0,19) e o atraso escolar (0,10) passam do limite de atenção; nenhuma variável chega ao alerta](figuras/14_deriva_por_ano.png)

| Variável | Média em 2022 e 2023 | 2024 | PSI em 2024 | 2025 | PSI em 2025 |
|---|---|---|---|---|---|
| IDA | 6,39 | 6,35 | 0,07 | 5,94 | 0,08 |
| IEG | 8,31 | 8,09 | 0,07 | 8,59 | 0,07 |
| IPV | 7,66 | 7,35 | 0,11 | 7,36 | 0,19 |
| Atraso escolar, em anos | 1,33 | 1,14 | 0,04 | 1,43 | 0,10 |
| Chance prevista | 12,6% | 12,9% | 0,00 | 16,5% | 0,02 |

- O IPV é o indicador que mais mudou. A média caiu 0,3 ponto, e a forma da distribuição mudou mais em 2025.
  Como o modelo compara o IPV com a média do ano, a queda da média não muda a conta; a mudança de forma, sim.
- O atraso escolar mudou em 2025, o ano da escala nova de fases. É o primeiro ponto a conferir quando a PEDE de
  2026 sair, para separar uma mudança nos alunos de uma mudança na forma de registrar a fase.
- O IDA caiu de 6,39 para 5,94 em média, mas a forma da distribuição pouco mudou (PSI de 0,08).
- A chance prevista subiu: em 2025, 319 alunos estão com risco alto, contra 271 em 2024. Pelo teste, a chance
  tende a sair baixa quando a taxa de Quartzo sobe, então o número real de 2026 pode ser maior.

Para 2024, o resultado de 2025 já é conhecido. Os critérios do quality gate, medidos de novo com as previsões
do endpoint, deram os mesmos números do teste: 67 dos 100 casos na lista, 55% entre as meninas, 77% entre
os meninos, Brier de 0,088 contra 0,121 e ganho de PR-AUC de 0,013, de −0,049 a 0,072. Esse último sinal
fica em atenção, porque o ganho cabe na margem de erro.

A lista feita com todos os 1.054 alunos de 2024 mostra o que a equipe teria recebido de verdade. Ela tinha
211 alunos e pegou 56 dos 100 casos. Dos 211, 108 não aparecem na PEDE de 2025: saíram do programa, por
conclusão, mudança ou desistência, que a base não distingue. O quality gate mediu a lista só com quem
continuou, e por isso chegou a 67%. Na prática, metade da lista é de alunos que não estarão no programa no
ano seguinte, e a equipe pode usar a mesma conversa para entender o motivo e tentar manter quem quer ficar.
O modelo não prevê a saída. Ela aparece porque os alunos de maior risco também são os que mais saem, como a
análise exploratória já mostrava: 56% de quem está em Quartzo não aparece no ano seguinte.

## 4. O que fazer com cada sinal

| Sinal | O que fazer |
|---|---|
| Deriva em atenção | Olhar a distribuição da variável e conferir se a coleta ou a escala mudou. O modelo continua em uso. |
| Deriva em alerta | Usar a lista só como ordem, sem mostrar a chance como número, e reavaliar o modelo com o ano novo. |
| Dados em alerta | Corrigir a coleta antes de usar a lista. As linhas recusadas estão na tabela `inferencias`, com o motivo. |
| Desempenho em alerta | Treinar de novo com o ano novo. A versão nova precisa passar no quality gate com um teste novo e ganhar também da versão em uso. |
| Empate com a regra simples | Se o empate continuar com a PEDE de 2026, a equipe pode usar só a regra simples, que não precisa de modelo, e guardar o modelo para a explicação. |
| Endpoint fora do ar ou com a versão errada | Rodar o job `publicacao`. |
| App desligado | Rodar `databricks bundle run app_consumo`. |

Quando a PEDE de 2026 sair, a ordem é: `pipeline_dados`, para trazer o ano novo; `monitoramento`, para medir o
que aconteceu com a lista de 2025; `treino`, com os pares que saem de 2022 a 2024; `promocao`, com os pares
que saem de 2025 como teste novo; e `publicacao`. A agenda do job `monitoramento` está pronta para rodar no dia
1 de cada mês, mas fica pausada enquanto o projeto não vai para produção.

## 5. Operação

- O endpoint publica, a cada minuto, o número de pedidos e de erros 4xx e 5xx (`databricks serving-endpoints
  export-metrics risco-quartzo`). Uma ferramenta como o Prometheus pode coletar esses números; a Free Edition
  não guarda o histórico.
- O tempo de resposta é medido a cada publicação pelo teste do endpoint: 0,09 s na mediana de dentro da
  Databricks e 26 s na primeira chamada depois de o endpoint desligar ([deploy.md](deploy.md), seção 5).
- O app guarda os registros de acesso na página `/logz`, que só o dono vê. Na Free Edition, ele para em até 24
  horas depois de ligado, e o sinal de operação traz a mensagem da Databricks com o motivo.
- O histórico de cada job fica na Databricks, e cada execução do monitoramento também vira um run do MLflow,
  com a tabela da deriva e o gráfico.

## 6. Acesso e segurança

| Recurso | Quem acessa |
|---|---|
| Tabelas do schema `passos_magicos` | só o dono e os administradores do workspace; nenhuma permissão foi dada a outros |
| Endpoint `risco-quartzo` | o dono e os administradores gerenciam; a identidade do app só consulta |
| App `risco-quartzo-app` | o dono e os administradores; para a equipe pedagógica usar, falta dar a ela a permissão `CAN_USE` no app |
| Experimento do MLflow | pasta `/Shared/passos-magicos`, no workspace |

Nenhum token fica no código. Os jobs usam a identidade de quem os roda, o app usa uma identidade própria com
permissão só de consulta no endpoint, e a CLI usa o login OAuth. O `.gitignore` bloqueia `.env`,
`.databrickscfg` e arquivos de chave.

## 7. Privacidade

Os dados são de crianças e adolescentes, e o cuidado vai em quatro frentes:

- Só o necessário entra no modelo: seis números por aluno, sem nome, sem data de nascimento e sem endereço.
- A planilha da PEDE não fica no repositório. Os nomes dos avaliadores de 2025 são descartados na ingestão, e a
  data de nascimento só fica na tabela `pede_prepared`, para ligar o aluno de 2024 ao de 2025.
- A tabela `inferencias` guarda o `id_aluno`, montado com o número do RA, porque a equipe precisa saber de quem
  é cada linha da lista. Ela deve ficar restrita à equipe pedagógica, e a lista não deve ser publicada.
- O app não guarda as planilhas enviadas, e só os seis campos vão ao modelo. Os registros de acesso do app, na
  Databricks, guardam o IP e o id de quem acessou.

Uma regra de retenção completaria esse cuidado: apagar da tabela `inferencias` as previsões de um ano depois que
o monitoramento daquele ano terminar, guardando só os números agregados da tabela `monitoramento`.

## 8. Limites de uso

São os mesmos limites da descrição do modelo no Unity Catalog e do topo do app:

- A chance serve para decidir com quem a equipe conversa primeiro. A decisão sobre cada aluno é da equipe.
- Ela não diz a causa de uma queda e não deve ser usada para negar vaga ou bolsa, tirar aluno do programa ou
  avaliar professor.
- O modelo só avalia alunos de 2022 a 2025. Para 2026, é preciso uma versão nova, com as médias do ano.
- A chance tende a sair baixa quando a taxa de Quartzo sobe. A faixa e a ordem valem mais do que o número.
- O modelo aprendeu só com alunos que continuaram no programa. Como a seção 3 mostra, metade da lista é de
  alunos que não aparecem no ano seguinte.

O [model_card.md](model_card.md) junta esses pontos com o desempenho do modelo.

## 9. Limitações do monitoramento

- O desempenho só aparece um ano depois. Até a PEDE de 2026, a única medida de 2025 é a deriva.
- O teste tem um ano só. Um ano de empate com a regra simples ainda não diz qual das duas é melhor.
- O PSI depende das faixas escolhidas. As faixas estão no código e não mudam de um ano para outro, para as
  medidas serem comparáveis.
- Sem a tabela de inferência do endpoint, o uso do app não é medido. A lista em lote cobre o uso principal.
