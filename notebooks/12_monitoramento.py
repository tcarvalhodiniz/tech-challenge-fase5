# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 12 · Monitoramento
# MAGIC
# MAGIC Compara cada ano com previsão na tabela `inferencias` com os anos do treino e grava os sinais na tabela
# MAGIC `monitoramento`:
# MAGIC
# MAGIC - dados: parte dos alunos que o contrato recusou;
# MAGIC - deriva: PSI dos indicadores, do atraso escolar e da chance prevista;
# MAGIC - desempenho: quando a PEDE seguinte já saiu, os critérios do quality gate medidos de novo e o que aconteceu
# MAGIC   com a lista do ano;
# MAGIC - operação: o endpoint pronto com a versão aprovada e o app ligado.
# MAGIC
# MAGIC Os limites estão em `config.MONITORAMENTO` e em `config.CRITERIOS`, e o plano, em `docs/monitoramento.md`.

# COMMAND ----------

# MAGIC %pip install --quiet "mlflow==2.22.0"

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

import os
import sys

# Sobe pelas pastas até achar a raiz do repositório, onde fica o pacote src
raiz = os.getcwd()
while raiz != "/" and not os.path.isdir(os.path.join(raiz, "src")):
    raiz = os.path.dirname(raiz)
if raiz not in sys.path:
    sys.path.insert(0, raiz)

import json
from datetime import datetime, timezone

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

from src import config, delta, endpoint, experimento, features, graficos_monitoramento, monitoramento, registro

dbutils.widgets.text("id_execucao", "manual")
dbutils.widgets.text("commit", "desconhecido")
id_execucao, commit = dbutils.widgets.get("id_execucao"), dbutils.widgets.get("commit")
print("Execução:", id_execucao, "| commit:", commit)

# COMMAND ----------

# MAGIC %md
# MAGIC ## A versão em uso e a referência
# MAGIC
# MAGIC A referência são todos os alunos dos anos do treino, com a chance que o endpoint dá para eles. São todos os
# MAGIC alunos, e não só os pares do treino, porque a lista de cada ano também é feita com todos.

# COMMAND ----------

api = WorkspaceClient().api_client.do
mlflow.set_registry_uri(registro.REGISTRO)
versao = int(mlflow.MlflowClient().get_model_version_by_alias(config.MODELO, registro.ALIAS).version)

tabela_de_features = spark.table(config.TABELAS["features"]).toPandas()
do_treino = tabela_de_features[tabela_de_features["ano"].isin(config.ANOS_TREINO)].sort_values(features.CHAVE, ignore_index=True)
referencia = monitoramento.prever_em_lote(do_treino, lambda entradas: endpoint.prever(api, entradas))
referencia = monitoramento.com_atraso(referencia[referencia["situacao"] == "prevista"])

inferencias = spark.table(config.TABELAS["inferencias"]).where(f"versao_modelo = {versao}").toPandas()
ultima = inferencias.groupby("ano")["feito_em"].transform("max") == inferencias["feito_em"]  # a previsão mais nova de cada ano
inferencias = inferencias[ultima]
pares = spark.table(config.TABELAS["pares"]).toPandas()
taxa_do_treino = features.juntar_aos_pares(pares[pares["conjunto"] == "treino"], tabela_de_features)["alvo"].mean()
print(f"Versão {versao}. Anos com previsão: {sorted(inferencias['ano'].unique())}. Referência: {len(referencia)} alunos de {config.ANOS_TREINO}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Os sinais de cada ano

# COMMAND ----------

sinais, derivas = [], []
for ano, lote in inferencias.groupby("ano"):
    previstos = monitoramento.com_atraso(lote[lote["situacao"] == "prevista"]).reset_index(drop=True)
    tabela_da_deriva = monitoramento.deriva(referencia, previstos)
    derivas.append(tabela_da_deriva.assign(ano=ano))
    sinais += monitoramento.sinais_de_dados(ano, lote) + monitoramento.sinais_de_deriva(ano, tabela_da_deriva)
    pares_do_ano = pares[pares["ano"] == ano]
    if pares_do_ano.empty:
        sinais.append(monitoramento.aguardando(ano))
    else:
        com_alvo = features.juntar_aos_pares(pares_do_ano, tabela_de_features)
        sinais += monitoramento.sinais_de_desempenho(ano, previstos, com_alvo, taxa_do_treino)

try:
    estado_do_app = api("GET", f"/api/2.0/apps/{config.APP}")
except Exception as erro:  # sem o app, o sinal fica como desligado
    print("Não foi possível ler o app:", erro)
    estado_do_app = None
sinais += monitoramento.sinais_de_operacao(endpoint.estado(api), versao, estado_do_app)

medido_em = datetime.now(timezone.utc).replace(microsecond=0)
tabela = monitoramento.tabela_de_sinais(sinais, id_execucao, medido_em, versao)
deriva = pd.concat(derivas, ignore_index=True)
display(tabela.drop(columns=["id_execucao", "medido_em", "versao_modelo"]).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## A deriva de cada variável

# COMMAND ----------

figura = graficos_monitoramento.deriva_por_ano(deriva)
display(figura)
display(deriva.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Registro
# MAGIC
# MAGIC Os sinais vão para a tabela `monitoramento`, que guarda o histórico de todas as execuções, e para um run do
# MAGIC MLflow, com a tabela da deriva e o gráfico.

# COMMAND ----------

delta.gravar(
    spark, tabela, monitoramento.COLUNAS, config.TABELAS["monitoramento"],
    "Sinais do monitoramento do modelo de risco de Quartzo, uma linha por medida, ano e execução", modo="append",
)
experimento.preparar()
medidas = monitoramento.medidas_para_o_mlflow(tabela)
run_do_monitoramento = experimento.registrar_monitoramento(
    f"Monitoramento {id_execucao}",
    {"versao_modelo": str(versao), "git_commit": commit, "id_execucao": id_execucao,
     "alertas": str(int((tabela["situacao"] == monitoramento.ALERTA).sum())), "atencao": str(int((tabela["situacao"] == monitoramento.ATENCAO).sum()))},
    medidas, {"sinais": tabela, "deriva": deriva, "deriva_por_ano": figura},
)
contagem = tabela["situacao"].value_counts().to_dict()
print("Run do monitoramento:", run_do_monitoramento, "| situação:", contagem)

# COMMAND ----------

dbutils.notebook.exit(json.dumps({"versao": versao, "run": run_do_monitoramento, "situacao": contagem}, ensure_ascii=False))
