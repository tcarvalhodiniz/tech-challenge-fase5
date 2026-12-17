# Evidências da execução na Databricks

Identificadores e resultados lidos das APIs da Databricks em 16/12/2026, sem o endereço do workspace e sem
e-mail. Com eles, quem tem acesso ao workspace encontra cada execução, run, versão e recurso citado nos
documentos.

## 1. Jobs

Uma execução com sucesso de cada job:

| Job | Execução | Início | Duração |
|---|---|---|---|
| `pipeline_dados` | 848536061616308 | 14/12/2026 13:41 | 4,4 min |
| `analise_exploratoria` | 490973555972754 | 14/12/2026 14:13 | 0,8 min |
| `treino` | 840673713236050 | 15/12/2026 09:31 | 4,9 min |
| `promocao` | 987756538922752 | 15/12/2026 09:36 | 1,7 min |
| `publicacao` | 918036512896162 | 15/12/2026 15:47 | 1,8 min |
| `monitoramento` | 376130222115088 | 16/12/2026 18:11 | 0,9 min |

## 2. MLflow

Experimento `/Shared/passos-magicos/risco-quartzo`:

| Etapa | Run | Commit | O que guarda |
|---|---|---|---|
| Treino | 2c96387e53f245508c1697729cf1c7ab | 51eaf11 | comparação dos modelos, um run filho por modelo |
| Modelo escolhido | 73a389b0300a4198b9517923a4772f4e | 51eaf11 | regressão logística com `C` de 0,3, o modelo gravado e a impressão digital 96fd6c262fbe |
| Quality gate | 1d247a8dd70d420d8f6cf2eb1ebe720c | 51eaf11 | decisão "aprovado", os seis critérios e os gráficos do teste |
| Teste do endpoint | 8ec12509b2aa40789a75f39714923c05 | 252c4a3 | contrato, impressão digital pelo endpoint e tempos |
| Monitoramento | 0166feea557543c98af0c08ffaac7170 | 4017b60 | sinais, deriva e o gráfico da deriva |

Os runs filhos do treino, com a PR-AUC nas duas validações (alunos que o modelo não viu / ano seguinte):

| Modelo | Papel | Run | PR-AUC |
|---|---|---|---|
| Regressão logística | candidato, escolhido | 73a389b0 | 0,462 / 0,518 |
| Gradient boosting | candidato | e0f930f8 | 0,473 / 0,473 |
| Regressão do INDE | candidato | aa8a2aae | 0,452 / 0,505 |
| Floresta aleatória | candidato | e43fe01c | 0,450 / 0,501 |
| Rede neural | candidato | 860ff915 | 0,447 / 0,520 |
| Regra simples (menor INDE) | baseline | 12309f98 | 0,384 / 0,405 |
| Mesma chance para todos | baseline | f7b2c1bc | 0,092 / 0,109 |

A regra de escolha e o motivo de ficar com a regressão logística estão em [treino.md](../treino.md).

## 3. Unity Catalog

| Campo | Valor |
|---|---|
| Modelo | `workspace.passos_magicos.risco_quartzo` |
| Versão | 1, situação READY, alias `aprovado` |
| Run de origem | 73a389b0300a4198b9517923a4772f4e |
| Etiquetas | commit, runs do treino e do quality gate, impressão digital e versões das tabelas |
| Linhagem | `pares_alvo` e `features_alunos` |

A assinatura está em [quality_gate.md](../quality_gate.md), seção 7.

## 4. Endpoint e app

| Recurso | Estado |
|---|---|
| Endpoint `risco-quartzo` | READY; serve `risco_quartzo-1`, a versão 1, em CPU Small, com desligamento sem uso |
| App `risco-quartzo-app` | RUNNING; recurso `endpoint-modelo` com permissão `CAN_QUERY` |

A entrada e a saída reais do endpoint estão em [deploy.md](../deploy.md), e as do app, em [app.md](../app.md).

## 5. Testes

| Onde | Resultado |
|---|---|
| Computador | 309 passaram, 2 pulados (sem o MLflow instalado) |
| Databricks, job `testes` | 297 passaram, 25 pulados (sem a planilha no workspace e sem o Streamlit) |
