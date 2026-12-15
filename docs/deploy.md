# Deploy e inferência

Este documento mostra como a versão aprovada do modelo chega ao endpoint `risco-quartzo` do Model Serving,
como chamar o endpoint e o que ele responde a entradas certas e erradas. O código está em
`src/endpoint.py`, e os notebooks `09_deploy` e `10_teste_endpoint` formam o job `publicacao`.

O endpoint serve a versão 1 de `workspace.passos_magicos.risco_quartzo`, a mesma que passou no quality gate.
No teste de 15/12/2026, ele recusou as cinco entradas com erro, dizendo o motivo, e respondeu igual à versão
do catálogo para os 1.248 pares de treino.

## 1. O que está no ar

| Campo | Valor |
|---|---|
| Endpoint | `risco-quartzo` |
| Modelo | `workspace.passos_magicos.risco_quartzo`, versão 1, a que tem o alias `aprovado` |
| Computação | CPU, tamanho Small, com até 4 pedidos ao mesmo tempo |
| Sem uso | desliga depois de 30 minutos e volta na primeira chamada |
| Caminho | `POST /serving-endpoints/risco-quartzo/invocations`, depois do endereço do workspace |
| Acesso | login da Databricks: token pessoal, OAuth ou o service principal de um app |

O endpoint não é público. Só chama quem tem acesso ao workspace e permissão no endpoint. Nenhum token fica
no código: os notebooks usam o login do próprio job, e quem chama de fora usa o token numa variável de
ambiente.

## 2. Como uma versão chega ao endpoint

O job `publicacao` tem duas tarefas:

1. `endpoint` lê a versão que tem o alias `aprovado` e confere, no run do quality gate anotado nela, que a
   decisão foi "aprovado" e que o run do modelo é o mesmo da versão. Depois cria o endpoint ou troca a
   versão servida e espera ele ficar pronto;
2. `teste_endpoint` chama o endpoint pelo caminho REST com os alunos inventados, com as entradas com erro
   e com os pares de treino, mede o tempo de resposta e grava tudo num run do MLflow.

Na primeira vez, a tarefa `endpoint` levou 2 minutos e meio, contando a instalação do MLflow no notebook. A
Databricks monta o ambiente do endpoint com as bibliotecas que foram registradas junto com o modelo.

O endpoint sempre serve a versão do alias. Para colocar uma versão nova no ar, o caminho é o mesmo dos
passos anteriores: `treino`, `promocao` e `publicacao`. Durante a troca, a versão anterior continua
respondendo e só sai quando a nova fica pronta. Para voltar a uma versão anterior, basta passar o alias para
ela e rodar o `publicacao` de novo:

```python
import mlflow
from src import registro

mlflow.set_registry_uri(registro.REGISTRO)
registro.aprovar(1)  # o alias aprovado volta para a versão 1
```

Se o endpoint já serve a versão do alias, com a mesma configuração, o job não mexe nele e só refaz o teste.

## 3. Como chamar

O pedido vai no formato `dataframe_split`: o nome das seis colunas e uma linha por aluno. Todos os campos
são números. O arquivo [exemplos/pedido.json](exemplos/pedido.json) tem dois alunos inventados:

```json
{
  "dataframe_split": {
    "columns": ["ano", "idade", "fase", "ida", "ieg", "ipv"],
    "data": [
      [2025.0, 12.0, 5.0, 7.5, 9.0, 8.0],
      [2025.0, 14.0, 4.0, 4.0, 7.0, 6.0]
    ]
  }
}
```

Com a CLI da Databricks logada:

```bash
databricks serving-endpoints query risco-quartzo --json @docs/exemplos/pedido.json
```

De qualquer sistema, com o endereço do workspace e um token da Databricks em variáveis de ambiente:

```bash
curl -X POST "$DATABRICKS_HOST/serving-endpoints/risco-quartzo/invocations" \
  -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  -H "Content-Type: application/json" \
  -d @docs/exemplos/pedido.json
```

Em Python, num notebook da Databricks ou com o SDK da Databricks instalado:

```python
from databricks.sdk import WorkspaceClient
from src import contrato, endpoint

resposta = endpoint.prever(WorkspaceClient().api_client.do, contrato.exemplo())
```

A resposta traz uma linha por aluno, na ordem do pedido:

| Campo | O que é |
|---|---|
| `probabilidade` | chance de o aluno estar em Quartzo no ano seguinte, se continuar no programa |
| `faixa` | risco alto a partir de 15%, médio a partir de 5% e baixo abaixo disso |
| `contribuicao_ida`, `contribuicao_ieg`, `contribuicao_ipv` | quanto da chance vem do indicador: a chance do aluno menos a que ele teria com o indicador na média do ano |
| `contribuicao_anos_atraso` | o mesmo para o atraso escolar, em comparação com 1 ano de atraso |

Para os dois alunos do exemplo, o endpoint respondeu assim (contribuições em pontos percentuais):

| Aluno | IDA | IEG | IPV | Atraso | Chance | Faixa | Pelo IDA | Pelo IEG | Pelo IPV | Pelo atraso |
|---|---|---|---|---|---|---|---|---|---|---|
| 1, 12 anos na fase 5 | 7,5 | 9,0 | 8,0 | 0 anos | 1,0% | baixo | −0,6 | 0,0 | −0,6 | −0,9 |
| 2, 14 anos na fase 4 | 4,0 | 7,0 | 6,0 | 3 anos | 54,1% | alto | +13,6 | +3,9 | +26,0 | +29,7 |

O primeiro aluno tem os três indicadores acima da média de 2025 e está na fase esperada para a idade, então
a chance fica perto de zero. No segundo, o que mais pesou foram os três anos de atraso e o IPV baixo. As
contribuições não somam a chance, porque cada uma compara o aluno com ele mesmo, trocando um indicador de
cada vez.

A chance é uma estimativa e tende a sair baixa quando a taxa de Quartzo sobe, como aconteceu no teste
([quality_gate.md](quality_gate.md), seção 5). Ela serve para ordenar os alunos e separar as faixas. A
decisão sobre cada aluno continua com a equipe.

## 4. Entrada com erro

O modelo confere cada linha antes de calcular. Se alguma estiver fora do contrato, o pedido inteiro volta
com status 400 e o motivo de cada linha errada. Com IDA 65 no segundo aluno:

```
HTTP 400
{"error_code": "BAD_REQUEST", "message": "linha 2: ida precisa ir de 0 a 10"}
```

O teste do job manda cinco erros, cada um nos dois alunos inventados. As respostas abaixo são as que o
endpoint devolveu:

| Caso | O que foi mandado | Resposta do endpoint |
|---|---|---|
| IDA fora da escala | IDA 65 | linha 1: ida precisa ir de 0 a 10 \| linha 2: ida precisa ir de 0 a 10 |
| IPV vazio | IPV sem valor (`null`) | linha 1: ipv está vazio ou não é um número \| linha 2: ipv está vazio ou não é um número |
| Ano sem média | ano 2026 | linha 1: ano precisa ir de 2022 a 2025 \| linha 2: ano precisa ir de 2022 a 2025 |
| Idade que não combina com a fase | idade 25 | linha 1: idade e fase não combinam \| linha 2: idade e fase não combinam |
| Campo que falta | sem a coluna `idade` | Model is missing inputs ['idade']. |

O último caso é barrado pelo MLflow, que confere as colunas pela assinatura antes de chamar o modelo. Por
isso a mensagem sai em inglês e, antes do motivo, repete os dados e o esquema.

## 5. O mesmo modelo e o tempo de resposta

O teste manda os 1.248 pares de treino para o endpoint e calcula a impressão digital das chances, como no
quality gate. O código precisa ser igual ao da versão carregada do catálogo:

| Origem | Impressão digital |
|---|---|
| Endpoint | 96fd6c262fbe |
| Versão 1 carregada do Unity Catalog | 96fd6c262fbe |
| Modelo medido no quality gate | 96fd6c262fbe |

Ou seja, o endpoint responde com o mesmo modelo que foi medido no teste e registrado.

Tempo do pedido até a resposta, nas duas execuções do teste em 15/12/2026:

| Chamada | De onde | Tempo |
|---|---|---|
| 1 aluno, 20 vezes | notebook na Databricks | de 0,04 a 0,07 s na mediana, 0,12 s no pior caso |
| 1.248 alunos, 3 vezes | notebook na Databricks | de 0,07 a 0,08 s na mediana |
| 2 alunos, com `curl` | meu computador | 0,7 s |
| Primeira chamada com o endpoint desligado | notebook na Databricks | 26 s |

De fora da Databricks, quase todo o tempo é da rede e da conexão segura. O modelo em si leva centésimos de
segundo. A demora grande é só quando o endpoint está desligado: na segunda execução do teste, ele estava
parado havia mais de 30 minutos, e a primeira chamada esperou 26 segundos até ele voltar.

## 6. Limitações

- A Free Edition limita o número de endpoints ativos e só tem CPU. Ela também tem uma cota diária de
  computação: se a cota acabar, o endpoint para até o dia seguinte.
- Com o desligamento automático, a primeira chamada depois de 30 minutos parado leva uns 26 segundos.
  Para um app usado poucas vezes por dia, isso é aceitável e economiza a cota, mas o app precisa avisar que
  a primeira resposta pode demorar.
- O modelo só aceita alunos de 2022 a 2025, porque compara o IDA, o IEG e o IPV com a média do ano. Para
  os alunos de 2026, vai ser preciso uma versão nova, com as médias de 2026, depois que a PEDE desse ano sair.
- O endpoint só responde. Ele não guarda as previsões. O registro das chamadas e o monitoramento ficam para
  o passo 9.
