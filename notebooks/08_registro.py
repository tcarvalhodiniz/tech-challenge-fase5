# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 08 · Registro do modelo
# MAGIC
# MAGIC Registra no Unity Catalog o modelo que o quality gate aprovou.
# MAGIC
# MAGIC Cada modelo aprovado vira uma versão numerada de `workspace.passos_magicos.risco_quartzo`. O alias
# MAGIC `aprovado` aponta para a versão em uso, e só muda depois que ela é carregada do catálogo e conferida.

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

from src import config, contrato, features, quality_gate, registro
from src.modelo import impressao_digital

# COMMAND ----------

# MAGIC %md
# MAGIC ## O resultado do quality gate
# MAGIC
# MAGIC Vale a última medida da tabela `quality_gate`. Se o modelo não passou em todos os critérios, o notebook
# MAGIC para aqui.

# COMMAND ----------

medidas = spark.table(config.TABELAS["gate"]).toPandas()
ultima = medidas[medidas["medido_em"] == medidas["medido_em"].max()]
display(ultima)
if quality_gate.decidir(ultima) != quality_gate.APROVADO:
    raise RuntimeError("O modelo não passou no quality gate e não pode ser registrado")

run_do_modelo = mlflow.get_run(ultima["run_modelo"].iloc[0])
run_do_treino = mlflow.get_run(run_do_modelo.data.tags["mlflow.parentRunId"])
digital = ultima["impressao_digital"].iloc[0]

# COMMAND ----------

# MAGIC %md
# MAGIC ## A versão no catálogo
# MAGIC
# MAGIC A descrição traz o resultado no teste, e as etiquetas dizem de onde a versão veio: os runs do treino e do
# MAGIC gate, o commit do código e as versões das tabelas.

# COMMAND ----------

mlflow.set_registry_uri(registro.REGISTRO)
parametros, etiquetas_do_modelo = run_do_treino.data.params, run_do_modelo.data.tags
medido_em = ultima["medido_em"].iloc[0]
quantos, anos = f"{int(parametros['pares_de_treino']):,}".replace(",", "."), parametros["anos_de_origem"].replace(", ", " e ")
descricao = (
    f"{run_do_modelo.info.run_name} treinada com {quantos} pares que saem de {anos}. "
    f"Passou no quality gate em {medido_em:%d/%m/%Y}: {'; '.join(ultima['detalhe'])}."
)
versao = registro.criar_versao(run_do_modelo.info.run_id, descricao, {
    "run_treino": run_do_treino.info.run_id, "run_quality_gate": etiquetas_do_modelo["run_quality_gate"], "git_commit": etiquetas_do_modelo["git_commit"],
    "impressao_digital": digital, "versao_pares_alvo": parametros["versao_pares_alvo"], "versao_features_alunos": parametros["versao_features_alunos"],
})
print(f"{config.MODELO}, versão {versao}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conferência da versão
# MAGIC
# MAGIC O modelo volta do catálogo, e não do run. Ele precisa ter a mesma impressão digital do modelo que passou no
# MAGIC gate e seguir o contrato. Só depois disso o alias passa para ele.

# COMMAND ----------

registrado = mlflow.pyfunc.load_model(f"models:/{config.MODELO}/{versao}")
pares = features.juntar_aos_pares(
    spark.table(config.TABELAS["pares"]).where("conjunto = 'treino'").toPandas(), spark.table(config.TABELAS["features"]).toPandas(),
)
entradas = pares[features.ENTRADAS].astype("float64")
if impressao_digital(registrado.predict(entradas)) != digital:
    raise RuntimeError("A versão registrada não prevê o mesmo que o modelo aprovado")
casos = contrato.conferir(registrado.predict, entradas)
display(casos)
if not casos["passou"].all():
    raise RuntimeError("A versão registrada não seguiu o contrato")

registro.aprovar(versao)

# COMMAND ----------

# MAGIC %md
# MAGIC ## A ficha da versão aprovada
# MAGIC
# MAGIC Lida do catálogo pelo alias, como o deploy vai fazer. A assinatura são as colunas que o modelo recebe e
# MAGIC devolve.

# COMMAND ----------

aprovada = mlflow.MlflowClient().get_model_version_by_alias(config.MODELO, registro.ALIAS)
ficha = {"nome": aprovada.name, "versao": aprovada.version, "alias": registro.ALIAS, "run_modelo": aprovada.run_id, **aprovada.tags, "descricao": aprovada.description}
display(pd.DataFrame([{"campo": campo, "valor": str(valor)} for campo, valor in ficha.items()]))

assinatura = registrado.metadata.signature
display(pd.DataFrame([
    {"sentido": sentido, "coluna": coluna.name, "tipo": coluna.type.name}
    for sentido, esquema in (("entrada", assinatura.inputs), ("saída", assinatura.outputs)) for coluna in esquema.inputs
]))

exemplo = contrato.exemplo()
display(exemplo.join(mlflow.pyfunc.load_model(f"models:/{config.MODELO}@{registro.ALIAS}").predict(exemplo)).round(3))

# COMMAND ----------

dbutils.jobs.taskValues.set(key="versao", value=versao)
dbutils.notebook.exit(json.dumps({"modelo": config.MODELO, "versao": versao, "alias": registro.ALIAS, "run_modelo": aprovada.run_id, "impressao_digital": digital}))
