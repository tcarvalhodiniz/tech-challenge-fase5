# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 09 · Deploy no Model Serving
# MAGIC
# MAGIC Coloca no endpoint `risco-quartzo` a versão do modelo que tem o alias `aprovado` no Unity Catalog.
# MAGIC
# MAGIC Antes de publicar, confere no run do quality gate que essa versão foi aprovada. O endpoint roda em CPU, no
# MAGIC menor tamanho, e desliga depois de 30 minutos sem chamadas. Se ele já existe, só a versão servida muda, e a
# MAGIC anterior continua respondendo até a nova ficar pronta.
# MAGIC
# MAGIC Para voltar a uma versão anterior, passe o alias `aprovado` para ela e rode o job `publicacao` de novo.
# MAGIC O teste do endpoint é a próxima tarefa do job, no notebook `10_teste_endpoint`.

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

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

from src import config, endpoint, registro

# COMMAND ----------

# MAGIC %md
# MAGIC ## A versão aprovada
# MAGIC
# MAGIC Vem do alias. O run do quality gate anotado na versão precisa ter a decisão "aprovado" e apontar para o
# MAGIC mesmo run de modelo que deu origem à versão.

# COMMAND ----------

mlflow.set_registry_uri(registro.REGISTRO)
aprovada = mlflow.MlflowClient().get_model_version_by_alias(config.MODELO, registro.ALIAS)
gate = mlflow.get_run(aprovada.tags["run_quality_gate"]).data.tags
if gate.get("decisao") != "aprovado" or gate.get("run_modelo") != aprovada.run_id:
    raise RuntimeError(f"A versão {aprovada.version} não tem um quality gate aprovado e não pode ir para o endpoint")
versao = int(aprovada.version)

display(pd.DataFrame([{"campo": campo, "valor": str(valor)} for campo, valor in {
    "modelo": config.MODELO, "versao": versao, "alias": registro.ALIAS, "run_modelo": aprovada.run_id,
    "run_quality_gate": aprovada.tags["run_quality_gate"], "decisao_do_gate": gate["decisao"], "git_commit": aprovada.tags.get("git_commit"),
    "impressao_digital": aprovada.tags.get("impressao_digital"),
}.items()]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Publicação
# MAGIC
# MAGIC A chamada à API usa o login do próprio job, sem token no código. Criar o endpoint leva uns 10 minutos,
# MAGIC porque a Databricks monta o ambiente com as bibliotecas que foram registradas junto com o modelo.

# COMMAND ----------

api = WorkspaceClient().api_client.do
feito = endpoint.publicar(api, versao)
print(f"Endpoint {config.ENDPOINT}: {feito}, versão {versao}")
descricao = endpoint.esperar(api)

# COMMAND ----------

servida = descricao["config"]["served_entities"][0]
display(pd.DataFrame([{"campo": campo, "valor": str(valor)} for campo, valor in {
    "endpoint": descricao["name"], "estado": descricao["state"]["ready"], "modelo": servida["entity_name"], "versao": servida["entity_version"],
    "tamanho": servida["workload_size"], "desliga_sem_uso": servida["scale_to_zero_enabled"], "caminho": endpoint.caminho_das_chamadas(),
    "configuracao": descricao["config"].get("config_version"),
}.items()]))
if endpoint.versao_servida(descricao) != versao:
    raise RuntimeError(f"O endpoint ficou pronto, mas não serve a versão {versao}")

# COMMAND ----------

dbutils.jobs.taskValues.set(key="versao", value=versao)
dbutils.notebook.exit(json.dumps({"endpoint": config.ENDPOINT, "versao": versao, "feito": feito, "configuracao": descricao["config"].get("config_version")}))
