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
  20% de menor INDE pega 61% dos casos.

O modelo mostra quem tem mais chance de chegar a Quartzo, mas não explica por quê. A decisão
sobre cada aluno continua com a equipe.

A definição completa, com a população, os critérios de aprovação do modelo e as limitações da base,
está em [docs/problema.md](docs/problema.md). O que os dados mostraram antes do treino está em
[docs/analise_exploratoria.md](docs/analise_exploratoria.md). As entradas do modelo e os cuidados contra
vazamento estão em [docs/features.md](docs/features.md).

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
| 5 | Baseline, modelos candidatos e MLflow | 3 e 4 | a fazer |
| 6 | Quality gate e registro no Unity Catalog | 5 e 6 | a fazer |
| 7 | Deploy no Model Serving e teste de entrada inválida | 7 | a fazer |
| 8 | App de consumo | 8 | a fazer |
| 9 | Monitoramento e governança | 9 | a fazer |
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
│   └── 05_features.py           # prepared → features do modelo, com as conferências de vazamento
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
│   ├── analise.py               # estatística da análise exploratória
│   └── graficos.py              # figuras do notebook e da documentação
├── tests/                       # testes locais com pytest
├── app/                         # app Streamlit que consome o endpoint
├── docs/
│   ├── problema.md              # objetivo, alvo, população, validação e critérios de aprovação
│   ├── dados.md                 # fonte, tabelas, correções, checagens e dicionário
│   ├── analise_exploratoria.md  # o que os dados mostraram e o que isso decide
│   ├── features.md              # entradas do modelo, o que ficou de fora e cuidados contra vazamento
│   ├── figuras/                 # gráficos da análise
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
- Python 3.11, a mesma versão do ambiente serverless, para rodar os testes locais com
  `pip install -r requirements.txt` e `pytest`.

Com a CLI logada, na raiz do repositório:

```bash
databricks bundle deploy
databricks bundle run pipeline_dados
databricks bundle run analise_exploratoria
```

O `deploy` envia o código para o workspace e cria os jobs. O `pipeline_dados` executa a ingestão, as
checagens, a montagem dos pares e as features, e cria o schema `passos_magicos`, o Volume com a planilha
e as tabelas descritas em [docs/dados.md](docs/dados.md). O `analise_exploratoria` lê essas tabelas e
gera os gráficos e os testes no próprio notebook. Se o workspace não conseguir baixar a planilha do GitHub, o job
para e mostra o comando `databricks fs cp` para enviar o arquivo pela CLI; depois é só rodar de
novo.

Os testes locais usam dados de exemplo. Para rodar também os testes com a planilha real, coloque
o arquivo em `data/` (a pasta fica fora do Git). Com a planilha lá, as figuras da documentação são
geradas de novo com:

```bash
python -m src.graficos "data/BASE DE DADOS PEDE - DATATHON.xlsx" docs/figuras
```

Os comandos das próximas etapas entram nesta seção conforme os passos forem concluídos.

---

## Autor

**Thiago Corrêa Carvalho Diniz** — RM 371212

Pós-Graduação AI Scientist — FIAP
