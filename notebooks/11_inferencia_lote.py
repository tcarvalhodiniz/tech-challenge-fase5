# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 11 · Inferência em lote
# MAGIC
# MAGIC Monta a lista de acompanhamento: chama o endpoint `risco-quartzo` com todos os alunos de cada ano que ainda
# MAGIC não tem previsão da versão em uso e grava o resultado na tabela `inferencias`.
# MAGIC
# MAGIC Os anos do treino ficam de fora, porque o modelo já viu esses alunos. Na primeira vez entram 2024, cujo
# MAGIC resultado em 2025 já é conhecido e serve para o monitoramento, e 2025, que é a lista para 2026. Alunos fora do
# MAGIC contrato não vão ao modelo: ficam na tabela com o motivo.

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

from databricks.sdk import WorkspaceClient

from src import config, delta, endpoint, features, monitoramento

dbutils.widgets.text("id_execucao", "manual")
id_execucao = dbutils.widgets.get("id_execucao")

# COMMAND ----------

# MAGIC %md
# MAGIC ## O que falta prever
# MAGIC
# MAGIC A versão vem do próprio endpoint, que é quem faz a previsão.

# COMMAND ----------

api = WorkspaceClient().api_client.do
versao = endpoint.versao_servida(endpoint.estado(api))
if versao is None:
    raise RuntimeError(f"O endpoint {config.ENDPOINT} não está pronto. Rode o job publicacao.")

TABELA = config.TABELAS["inferencias"]
alunos = spark.table(config.TABELAS["features"]).toPandas()
ja_previstos = []
if spark.catalog.tableExists(TABELA):
    ja_previstos = [linha["ano"] for linha in spark.sql(f"SELECT DISTINCT ano FROM {TABELA} WHERE versao_modelo = {versao}").collect()]
anos = monitoramento.anos_pendentes(alunos["ano"].unique(), ja_previstos)
print(f"Versão {versao}. Já previstos: {sorted(ja_previstos) or 'nenhum ano'}. A prever: {anos or 'nenhum ano'}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Previsão
# MAGIC
# MAGIC Todos os alunos vão num pedido só. A lista marca os 20% de maior chance de cada ano.

# COMMAND ----------

if anos:
    do_lote = alunos[alunos["ano"].isin(anos)].sort_values(features.CHAVE, ignore_index=True)
    lote = monitoramento.prever_em_lote(do_lote, lambda entradas: endpoint.prever(api, entradas))
    feito_em = datetime.now(timezone.utc).replace(microsecond=0)
    delta.gravar(
        spark, monitoramento.registros_de_inferencia(lote, id_execucao, feito_em, versao), monitoramento.COLUNAS_INFERENCIAS, TABELA,
        "Previsões em lote do modelo de risco de Quartzo, uma linha por aluno e ano, com a versão do modelo", modo="append",
    )
    resumo = lote.groupby("ano").agg(
        alunos=("id_aluno", "size"), previstos=("situacao", lambda s: int((s == "prevista").sum())),
        recusados=("situacao", lambda s: int((s == "recusada").sum())), na_lista=("na_lista", "sum"), chance_media=("probabilidade", "mean"),
    ).reset_index()
    display(resumo.round(3))
    display(lote.groupby(["ano", "faixa"]).size().unstack(fill_value=0).reset_index())
else:
    resumo = None
    print("Nada a prever: todos os anos já têm previsão da versão em uso.")

# COMMAND ----------

dbutils.notebook.exit(json.dumps({
    "versao": versao, "anos": anos, "alunos": 0 if resumo is None else int(resumo["alunos"].sum()),
    "recusados": 0 if resumo is None else int(resumo["recusados"].sum()),
}))
