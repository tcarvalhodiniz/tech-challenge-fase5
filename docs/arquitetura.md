# Arquitetura

Este documento junta as peças da solução: de onde vêm os dados, que job faz cada etapa, que tabela cada
etapa grava, quem acessa o quê e em que ambiente cada parte roda. Tudo roda na Databricks Free Edition, com
computação serverless, e é criado pelo bundle do `databricks.yml`.

## 1. Visão geral

```mermaid
flowchart TB
    subgraph dados["Dados: job pipeline_dados"]
        A["Planilha da PEDE 2022 a 2025<br/>repositório público da FIAP"] --> B["Volume landing"]
        B --> C["pede_raw_2022 a pede_raw_2025"]
        C --> D["pede_prepared"]
        C -.-> Q["pede_quarentena e qualidade_checagens"]
        D --> E["pares_alvo e pares_funil"]
        D --> F["features_alunos"]
    end
    subgraph modelo["Modelo: jobs treino e promocao"]
        E --> G["Treino e comparação<br/>experimento do MLflow"]
        F --> G
        G --> H{"Quality gate<br/>tabela quality_gate"}
        H -->|aprovado| I["risco_quartzo, versão 1<br/>alias aprovado no Unity Catalog"]
    end
    subgraph uso["Uso: jobs publicacao e monitoramento, app"]
        I --> J["Endpoint risco-quartzo<br/>Model Serving"]
        J --> K["App risco-quartzo-app<br/>Databricks Apps"]
        J --> L["Lista em lote<br/>tabela inferencias"]
        L --> M["Monitoramento<br/>tabela monitoramento e MLflow"]
    end
```

O fluxo vai de cima para baixo, e cada caixa tem um dono só. A etapa seguinte lê o que a anterior gravou: o
treino lê as tabelas, o quality gate lê o run do treino, o deploy lê o alias, e o app e o monitoramento chamam
o endpoint. Nenhuma etapa pula outra.

## 2. Jobs

| Job | Tarefas e notebooks | Lê | Grava | Tempo |
|---|---|---|---|---|
| `pipeline_dados` | `ingestao_raw` (01), `qualidade_prepared` (02), `alvo_e_pares` (03), `features` (05) | planilha da FIAP | Volume e tabelas de dados | 3 a 4 min |
| `analise_exploratoria` | `analise_exploratoria` (04) | tabelas de dados | gráficos e testes no notebook | 1 min |
| `treino` | `treino` (06) | `pares_alvo` e `features_alunos` | runs no MLflow | 5 min |
| `promocao` | `quality_gate` (07), `modelo_aprovado` (condição), `registro` (08) | run do treino e pares de teste | `quality_gate`, versão e alias no Unity Catalog | 2 min |
| `publicacao` | `endpoint` (09), `teste_endpoint` (10) | versão com o alias `aprovado` | endpoint e run do teste no MLflow | 2 min, ou 3 na primeira vez |
| `monitoramento` | `inferencia_lote` (11), `monitoramento` (12) | endpoint, `features_alunos` e `pares_alvo` | `inferencias`, `monitoramento` e run no MLflow | 1 a 2 min |
| `testes` | `pytest` | código do repositório | resultado no notebook | 1 min |

O app é um recurso à parte do bundle, o `app_consumo`, que envia a pasta `app/` e liga o `risco-quartzo-app`.
O `registro` só roda se o quality gate aprovar, e o `teste_endpoint` só roda depois de o endpoint ficar
pronto. A agenda do `monitoramento` (dia 1 de cada mês) fica pausada enquanto o projeto não vai para produção.

## 3. Tabelas

Todas ficam no schema `workspace.passos_magicos`, com comentário no catálogo para a tabela e para cada coluna.

| Tabela | Linhas | Gravada por | Como | O que guarda |
|---|---|---|---|---|
| `pede_raw_2022` a `pede_raw_2025` | 860, 1.014, 1.156 e 1.062 | `pipeline_dados` | sobrescreve | cada aba como veio, em texto |
| `pede_prepared` | 4.092 | `pipeline_dados` | sobrescreve | colunas padronizadas dos quatro anos |
| `pede_quarentena` | 0 | `pipeline_dados` | sobrescreve | linhas reprovadas nas checagens bloqueantes, com o motivo |
| `qualidade_checagens` | 1.272 | `pipeline_dados` | acrescenta | a contagem de cada checagem, por execução e ano |
| `pares_alvo` | 1.971 | `pipeline_dados` | sobrescreve | pares de anos com o alvo |
| `pares_funil` | 18 | `pipeline_dados` | sobrescreve | quantos alunos restam em cada etapa da montagem dos pares |
| `features_alunos` | 3.876 | `pipeline_dados` | sobrescreve | entradas e features por aluno e ano, com chave primária |
| `quality_gate` | 18 | `promocao` | acrescenta | cada critério de cada medida no teste |
| `inferencias` | 2.085 | `monitoramento` | acrescenta | lista em lote de 2024 e 2025, com a versão do modelo |
| `monitoramento` | 46 | `monitoramento` | acrescenta | sinais de cada execução |

O detalhe das tabelas de dados está em [dados.md](dados.md), e o das tabelas do modelo em uso, em
[monitoramento.md](monitoramento.md).

## 4. Identidades e permissões

| Quem | Como entra | O que pode |
|---|---|---|
| Dono do projeto | login OAuth da CLI e da interface | tudo no schema, nos jobs, no endpoint e no app |
| Jobs | identidade de quem os roda | o mesmo que o dono |
| App `risco-quartzo-app` | identidade própria (service principal), criada com o app | só consultar o endpoint |
| Equipe pedagógica | login da Databricks | abrir o app, depois de receber a permissão `CAN_USE` |

Nenhuma senha ou token fica no repositório. A seção 6 do [monitoramento.md](monitoramento.md) tem o estado
das permissões conferido na Databricks.

## 5. Ambientes

| Parte | Ambiente |
|---|---|
| Notebooks dos jobs | serverless, ambiente 4: Python 3.12.3, scikit-learn 1.6.1, pandas 2.2.3 e numpy 2.1.3; o MLflow 2.22.0 é instalado no notebook que precisa dele |
| Endpoint | contêiner montado pela Databricks com as bibliotecas registradas junto com o modelo, nas mesmas versões do treino |
| App | Databricks Apps: Python 3.11, Streamlit 1.38.0 e SDK da Databricks 0.33.0, que já vêm instalados |
| Testes locais | Python 3.12 ou mais novo, com o `requirements.txt` |

Cada notebook pede o ambiente 4 no cabeçalho. Sem isso, a Databricks escolhe a versão, e dois jobs podiam
rodar com scikit-learn diferentes. O `tests/test_notebooks.py` cobra o cabeçalho em todo notebook.

## 6. Reprodutibilidade

- O bundle cria os jobs, as tarefas e o app a partir do repositório. O endereço do workspace vem do login da
  CLI, e não do código.
- A ingestão confere o hash da planilha. Se a FIAP trocar o arquivo, o pipeline para e avisa.
- O treino usa sementes fixas. Rodado de novo a partir da `main`, ele gerou o mesmo modelo: a mesma impressão
  digital (96fd6c262fbe), que é um código das chances previstas para os pares de treino.
- Cada run de treino guarda as versões das tabelas que leu (`pares_alvo@v13`, `features_alunos@v27`), e a
  versão no Unity Catalog guarda o commit do código e os runs do treino e do quality gate.
- O teste do endpoint confere que ele dá a mesma impressão digital da versão do catálogo.
- Os testes rodam no computador e, com o job `testes`, no mesmo ambiente dos jobs.

## 7. Limites da Free Edition e o que o projeto faz com eles

| Limite | O que o projeto faz |
|---|---|
| Só computação serverless, com cota diária | jobs curtos, com o ambiente fixado |
| Model Serving só em CPU e com poucos endpoints | um endpoint, no menor tamanho, que desliga sem uso; a primeira chamada depois de desligado leva uns 26 s |
| Sem tabela de inferência no endpoint de modelo próprio | a lista em lote grava a tabela `inferencias` |
| Tabelas de sistema de uso e de cobrança ainda não liberadas | o monitoramento usa as tabelas do próprio projeto |
| Até 3 apps, que param 24 horas depois de ligados, ou antes, quando a plataforma decide | o monitoramento avisa quando o app está desligado, e `databricks bundle run app_consumo` liga de novo |
| Internet de saída restrita | a planilha veio do GitHub sem problema; se falhar, o pipeline mostra como enviar o arquivo pela CLI |

## 8. Onde está cada decisão

| Decisão | Documento |
|---|---|
| Alvo, população, validação temporal e critérios do quality gate | [problema.md](problema.md) |
| Correções e checagens dos dados | [dados.md](dados.md) |
| O que os dados mostraram antes do treino | [analise_exploratoria.md](analise_exploratoria.md) |
| Entradas, features e cuidados contra vazamento | [features.md](features.md) |
| Modelos comparados e a escolha | [treino.md](treino.md) |
| Resultado no teste e a promoção | [quality_gate.md](quality_gate.md) |
| Endpoint e chamadas | [deploy.md](deploy.md) |
| App de consumo | [app.md](app.md) |
| Monitoramento, acesso e privacidade | [monitoramento.md](monitoramento.md) |
| Ficha do modelo | [model_card.md](model_card.md) |
