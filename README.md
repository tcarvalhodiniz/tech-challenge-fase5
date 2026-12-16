# Passos Mágicos: risco de Quartzo no ano seguinte

> Pós-Graduação em AI Scientist (FIAP) · Tech Challenge da Fase 5 · Datathon Databricks + Passos Mágicos

Pipeline de machine learning construído e publicado na Databricks Free Edition. A partir dos
indicadores de um aluno em um ano, o modelo estima a chance de ele estar na pedra Quartzo no
ano seguinte. Todo o treino fica registrado no MLflow. O modelo é versionado no Unity Catalog,
servido por um endpoint REST e consumido por um app.

---

## 1. Contexto

A Associação Passos Mágicos atende crianças e jovens de Embu-Guaçu (SP) e acompanha o
desenvolvimento de cada um pela PEDE, a Pesquisa Extensiva do Desenvolvimento Educacional.
Todo ano o aluno recebe sete indicadores:

| Indicador | O que mede |
|---|---|
| IAN | adequação do aluno à fase ideal para a idade |
| IDA | desempenho acadêmico (média de matemática, português e inglês) |
| IEG | engajamento nas tarefas |
| IAA | autoavaliação do aluno |
| IPS | aspectos psicossociais, avaliados por psicólogos |
| IPP | aspectos psicopedagógicos |
| IPV | ponto de virada |

A combinação ponderada desses indicadores forma o INDE, e o INDE define a pedra do aluno:

| Pedra | INDE |
|---|---|
| Quartzo | abaixo de 6 |
| Ágata | de 6 a 7 |
| Ametista | de 7 a 8 |
| Topázio | 8 ou mais |

Conferi esses cortes na base de 2022 a 2025. O corte de Quartzo é o mesmo em todos os anos.

## 2. Problema e alvo

Quero ajudar a equipe pedagógica a perceber cedo quais alunos precisam de mais atenção. Por
isso a pergunta do modelo é: com os indicadores deste ano, qual a chance de o aluno estar em
Quartzo no ano que vem?

- As entradas vêm só do ano atual. O modelo nunca vê informação do ano que ele tenta prever.
- Cada exemplo é um par de anos seguidos do mesmo aluno (2022→2023, 2023→2024 e 2024→2025).
  São 1.971 pares, com 226 casos de Quartzo no ano seguinte (11,5%).
- A validação é temporal. O treino usa os pares que saem de 2022 e 2023, e o teste usa os que saem
  de 2024, como se o modelo fosse aplicado num ano que ele ainda não viu.
- A referência a superar é simples: ordenar os alunos pelo INDE do ano. No treino, uma lista com os
  20% de menor INDE pega 60% dos casos.
- O modelo escolhido é uma regressão logística com quatro features: IDA, IEG, IPV e anos de atraso. Nos
  mesmos pares, sempre em alunos que ele não viu, a lista de 20% pega 67% dos casos.
- No teste, a lista do modelo pega 67 dos 100 casos, e a da regra simples, 64. O modelo passou em todos os
  critérios de aprovação, mas essa diferença cabe na margem de erro: em 2025 os dois empataram. O que ele
  acrescenta é a chance de cada aluno e quanto cada indicador pesou.

O modelo mostra quem tem mais chance de chegar a Quartzo e o que pesou na conta, mas isso não diz a causa
da queda. A decisão sobre cada aluno continua com a equipe.

A definição completa, com a população, os critérios de aprovação do modelo e as limitações da base,
está em [docs/problema.md](docs/problema.md). O que os dados mostraram antes do treino está em
[docs/analise_exploratoria.md](docs/analise_exploratoria.md). As entradas do modelo e os cuidados contra
vazamento estão em [docs/features.md](docs/features.md). Os modelos comparados, a escolha e a análise de
erros estão em [docs/treino.md](docs/treino.md). O resultado no teste, a decisão e a versão registrada
estão em [docs/quality_gate.md](docs/quality_gate.md). O endpoint, como chamar e as respostas a entradas com
erro estão em [docs/deploy.md](docs/deploy.md). O app que a equipe usa para consultar o modelo, com a resposta
explicada, está em [docs/app.md](docs/app.md). O acompanhamento depois do deploy, com acesso, privacidade e
limites de uso, está em [docs/monitoramento.md](docs/monitoramento.md), e a ficha do modelo, em
[docs/model_card.md](docs/model_card.md).

## 3. Arquitetura

```mermaid
flowchart TB
    A["Planilha PEDE 2022 a 2025<br/>repositório público da FIAP"] --> B["Volume no Unity Catalog<br/>arquivo original"]
    B --> C["Delta raw<br/>uma tabela por ano"]
    C --> D["Delta prepared<br/>colunas padronizadas e checagens de qualidade"]
    D --> E["Pares de anos e features<br/>entradas do ano atual e alvo do ano seguinte"]
    E --> F["Treino e avaliação<br/>baseline e modelos candidatos no MLflow"]
    F --> G{"Quality gate"}
    G -->|aprovado| H["Unity Catalog<br/>modelo versionado"]
    H --> I["Model Serving<br/>endpoint REST"]
    I --> J["App Streamlit e cliente Python"]
    I --> K["Registro das inferências"]
    K --> L["Monitoramento<br/>drift e qualidade dos dados"]
```

Tudo roda na Databricks Free Edition, com computação serverless.

## 4. Etapas

| Passo | Entrega | Requisito do enunciado | Situação |
|---|---|---|---|
| 0 | Conta, CLI e teste de deploy na Free Edition | | concluído |
| 1 | Estrutura do repositório | 10 | concluído |
| 2 | Ingestão em Delta e checagens de qualidade | 2 | concluído |
| 3 | Análise exploratória, alvo e validação | 1 | concluído |
| 4 | Features sem vazamento | 2 | concluído |
| 5 | Baseline, modelos candidatos e MLflow | 3 e 4 | concluído |
| 6 | Quality gate e registro no Unity Catalog | 5 e 6 | concluído |
| 7 | Deploy no Model Serving e teste de entrada inválida | 7 | concluído |
| 8 | App de consumo | 8 | concluído |
| 9 | Monitoramento e governança | 9 | concluído |
| 10 | Documentação e reprodutibilidade | 10 | a fazer |
| 11 | Apresentação e vídeo | entregas 09 e 10 | a fazer |

## 5. Estrutura do repositório

```
tech-challenge-fase5/
├── databricks.yml               # bundle: jobs do pipeline na Databricks
├── notebooks/                   # notebooks da Databricks, na ordem do pipeline
│   ├── 01_ingestao_raw.py       # planilha → Volume → uma tabela raw por ano
│   ├── 02_qualidade_prepared.py # raw → prepared, quarentena e registro das checagens
│   ├── 03_alvo_e_pares.py       # prepared → pares de anos com o alvo
│   ├── 04_analise_exploratoria.py # gráficos e testes que orientam o modelo
│   ├── 05_features.py           # prepared → features do modelo, com as conferências de vazamento
│   ├── 06_treino.py             # compara os modelos, escolhe um e registra tudo no MLflow
│   ├── 07_quality_gate.py       # mede o modelo escolhido no teste e decide se ele pode ser registrado
│   ├── 08_registro.py           # modelo aprovado → versão no Unity Catalog
│   ├── 09_deploy.py             # versão com o alias aprovado → endpoint risco-quartzo
│   ├── 10_teste_endpoint.py     # chamadas ao endpoint com entradas certas e erradas
│   ├── 11_inferencia_lote.py    # lista de cada ano novo, pelo endpoint → tabela inferencias
│   └── 12_monitoramento.py      # dados, deriva, desempenho e operação → tabela monitoramento
├── src/                         # código usado pelos notebooks, pelo app e pelos testes
│   ├── config.py                # nomes no Unity Catalog, fonte dos dados, alvo e critérios
│   ├── ingestao.py              # leitura da planilha e remoção de dados pessoais
│   ├── preparacao.py            # padronização das abas de 2022 a 2025
│   ├── qualidade.py             # checagens de qualidade
│   ├── delta.py                 # gravação das tabelas com comentários no catálogo
│   ├── pares.py                 # ligação do aluno entre os anos, população e alvo
│   ├── features.py              # contrato de entrada e cálculo das features
│   ├── selecao.py               # comparação dos conjuntos de colunas
│   ├── validacao.py             # divisões para escolher o modelo, sem usar o teste
│   ├── metricas.py              # PR-AUC, recall na lista e regra de referência
│   ├── avaliacao.py             # desempenho nas validações, com margem de erro
│   ├── treino.py                # baselines, modelos candidatos, busca e regra de escolha
│   ├── diagnostico.py           # tamanho da lista, calibração e erros do modelo escolhido
│   ├── modelo.py                # contrato, features, previsão e explicação, como no endpoint
│   ├── servico.py               # o modelo no formato do MLflow
│   ├── contrato.py              # teste do contrato, com entradas certas e erradas
│   ├── experimento.py           # registro do treino, do quality gate e do teste do endpoint no MLflow
│   ├── quality_gate.py          # critérios medidos no teste e decisão
│   ├── registro.py              # versão e alias do modelo no Unity Catalog
│   ├── endpoint.py              # criação do endpoint, troca de versão e chamadas REST
│   ├── monitoramento.py         # previsão em lote, PSI, desempenho real e sinais com limites
│   ├── analise.py               # estatística da análise exploratória
│   ├── graficos.py              # figuras da análise exploratória
│   ├── graficos_treino.py       # figuras do treino e do quality gate
│   └── graficos_monitoramento.py # figura da deriva de cada ano
├── tests/                       # testes locais com pytest
├── app/                         # app do Databricks Apps que consulta o endpoint
│   ├── app.py                   # tela em Streamlit: um aluno, lista de acompanhamento e sobre o modelo
│   ├── cliente.py               # chamada ao endpoint, com as mensagens de erro em português
│   ├── leitura.py               # números, frases, faixas e lista de acompanhamento
│   ├── app.yaml                 # comando do app e nome do endpoint, que vem do recurso do app
│   └── requirements.txt         # versões que o Databricks Apps já traz
├── docs/
│   ├── problema.md              # objetivo, alvo, população, validação e critérios de aprovação
│   ├── dados.md                 # fonte, tabelas, correções, checagens e dicionário
│   ├── analise_exploratoria.md  # o que os dados mostraram e o que isso decide
│   ├── features.md              # entradas do modelo, o que ficou de fora e cuidados contra vazamento
│   ├── treino.md                # modelos comparados, escolha, análise de erros e registro no MLflow
│   ├── quality_gate.md          # resultado no teste, decisão e versão registrada
│   ├── deploy.md                # endpoint, como chamar, entradas com erro e tempo de resposta
│   ├── app.md                   # app de consumo: telas, erros, uso responsável e como rodar
│   ├── monitoramento.md         # sinais, limites, ações, acesso, privacidade e limites de uso
│   ├── model_card.md            # ficha do modelo em uso
│   ├── exemplos/                # pedido de exemplo para o endpoint
│   ├── figuras/                 # gráficos da análise, do treino e do teste
│   └── evidencias/              # prints da execução na Databricks
├── pytest.ini
└── requirements.txt
```

## 6. Dados e privacidade

A planilha da PEDE não fica neste repositório. Ela está no
[repositório público da FIAP](https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon)
e é carregada num Volume da Databricks. Os alunos já vêm anonimizados. A aba de 2025 traz o
primeiro nome dos avaliadores, e essas colunas são descartadas na ingestão, antes de qualquer
tabela. A data de nascimento fica só na tabela `pede_prepared`, para ligar o aluno de 2024 ao de
2025, porque o RA recomeça em 2025. As tabelas seguintes identificam o aluno por um `id_aluno`,
montado com o número do RA, e não têm a data de nascimento.

As correções feitas na base (como as datas de nascimento de 2023, que vieram com dia e mês
trocados) e as checagens de qualidade estão em [docs/dados.md](docs/dados.md).

Nenhuma credencial fica no código. O acesso à Databricks usa o login da CLI.

## 7. Como reproduzir

Pré-requisitos:

- conta na [Databricks Free Edition](https://www.databricks.com/learn/free-edition);
- [Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install) 1.30 ou mais
  nova, com login feito por `databricks auth login --host <endereço do seu workspace>`;
- Python 3.12, para rodar os testes locais com `pip install -r requirements.txt` e `pytest`. O
  `requirements.txt` tem as versões do ambiente serverless 4, que cada notebook pede no cabeçalho.

Com a CLI logada, na raiz do repositório:

```bash
databricks bundle deploy
databricks bundle run pipeline_dados
databricks bundle run analise_exploratoria
databricks bundle run treino
databricks bundle run promocao
databricks bundle run publicacao
databricks bundle run app_consumo
databricks bundle run monitoramento
```

O `deploy` envia o código para o workspace e cria os jobs. O `pipeline_dados` executa a ingestão, as
checagens, a montagem dos pares e as features, e cria o schema `passos_magicos`, o Volume com a planilha
e as tabelas descritas em [docs/dados.md](docs/dados.md). O `analise_exploratoria` lê essas tabelas e
gera os gráficos e os testes no próprio notebook. O `treino` compara os modelos e registra a comparação e
o modelo escolhido no experimento `/Shared/passos-magicos/risco-quartzo` do MLflow. O `promocao` mede esse
modelo nos pares de teste e, se ele passar em todos os critérios, cria uma versão no Unity Catalog. O
`publicacao` coloca a versão aprovada no endpoint `risco-quartzo` do Model Serving e testa o endpoint com
entradas certas e erradas. Na primeira vez, a criação do endpoint leva uns 2 minutos. Os exemplos de chamada
estão em [docs/deploy.md](docs/deploy.md). O `app_consumo` envia o código da pasta `app/` e liga o app
`risco-quartzo-app`, que consulta o endpoint com uma identidade própria, com permissão só de consulta. Na Free
Edition, o app para sozinho 24 horas depois de ligado; para ligar de novo, basta repetir o comando. O
`monitoramento` faz a lista de cada ano novo pelo endpoint, grava a tabela `inferencias` e mede os sinais de
dados, deriva, desempenho e operação na tabela `monitoramento`.

Se o workspace não conseguir baixar a planilha do GitHub, o `pipeline_dados` para e mostra o comando
`databricks fs cp` para enviar o arquivo pela CLI; depois é só rodar de novo.

Os testes locais usam dados de exemplo. Para rodar também os testes com a planilha real, coloque
o arquivo em `data/` (a pasta fica fora do Git). Com a planilha lá, as figuras da análise (01 a 07) são
geradas de novo com:

```bash
python -m src.graficos "data/BASE DE DADOS PEDE - DATATHON.xlsx" docs/figuras
```

As figuras do treino (08 a 11), as do teste (12 e 13) e a do monitoramento (14) são as que os jobs `treino`,
`promocao` e `monitoramento` gravam no MLflow.

Os comandos das próximas etapas entram nesta seção conforme os passos forem concluídos.

---

## Autor

**Thiago Corrêa Carvalho Diniz** — RM 371212

Pós-Graduação AI Scientist — FIAP
