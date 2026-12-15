# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 10 · Teste do endpoint
# MAGIC
# MAGIC Chama o endpoint `risco-quartzo` pelo caminho REST, como um sistema de fora faria, e confere quatro coisas:
# MAGIC
# MAGIC 1. a resposta para dois alunos inventados;
# MAGIC 2. as cinco entradas com erro do contrato, que precisam voltar recusadas com o motivo;
# MAGIC 3. se o endpoint responde igual à versão registrada no Unity Catalog;
# MAGIC 4. o tempo de resposta.
# MAGIC
# MAGIC O resultado fica num run do MLflow, no mesmo experimento do treino. O job falha se o endpoint não seguir
# MAGIC o contrato ou responder diferente da versão registrada.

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
import time

import mlflow
import pandas as pd
from databricks.sdk import WorkspaceClient

from src import config, contrato, endpoint, experimento, features, registro
from src.modelo import impressao_digital

dbutils.widgets.text("id_execucao", "manual")
dbutils.widgets.text("commit", "desconhecido")
id_execucao, commit = dbutils.widgets.get("id_execucao"), dbutils.widgets.get("commit")
print("Execução:", id_execucao, "| commit:", commit)

# COMMAND ----------

# MAGIC %md
# MAGIC ## A versão no ar
# MAGIC
# MAGIC O endpoint precisa estar pronto e servir a versão que tem o alias `aprovado`.

# COMMAND ----------

api = WorkspaceClient().api_client.do
versao = endpoint.versao_servida(endpoint.estado(api))
mlflow.set_registry_uri(registro.REGISTRO)
cliente = mlflow.MlflowClient()
aprovada = cliente.get_model_version_by_alias(config.MODELO, registro.ALIAS)
if versao is None or versao != int(aprovada.version):
    raise RuntimeError(f"O endpoint serve a versão {versao}, e a aprovada é a {aprovada.version}. Rode o job publicacao.")
servida = cliente.get_model_version(config.MODELO, str(versao))
print(f"{config.ENDPOINT} serve {config.MODELO}, versão {versao}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Uma previsão
# MAGIC
# MAGIC Dois alunos inventados, o primeiro com indicadores bons e o segundo com IDA baixo e três anos de atraso.
# MAGIC A resposta traz a chance de estar em Quartzo no ano seguinte, a faixa de risco e quanto cada indicador
# MAGIC somou ou tirou da chance, em comparação com um aluno na média do ano e com 1 ano de atraso.

# COMMAND ----------

exemplo = contrato.exemplo()
inicio = time.perf_counter()
resposta = endpoint.prever(api, exemplo)
primeira = time.perf_counter() - inicio
print("Pedido:", json.dumps(endpoint.corpo(exemplo)))
display(exemplo.join(resposta).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Entradas com erro
# MAGIC
# MAGIC A primeira linha manda os pares de treino, que precisam voltar com uma resposta por aluno. As outras cinco
# MAGIC trazem um erro cada, nos alunos inventados. A coluna `resposta` mostra o motivo que o endpoint devolveu.

# COMMAND ----------

pares = features.juntar_aos_pares(
    spark.table(config.TABELAS["pares"]).where("conjunto = 'treino'").toPandas(), spark.table(config.TABELAS["features"]).toPandas(),
)
entradas = pares[features.ENTRADAS].astype("float64")
casos = contrato.conferir(lambda alunos: endpoint.prever(api, alunos), entradas)
display(casos)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. O mesmo modelo
# MAGIC
# MAGIC A impressão digital é um código das chances previstas para os pares de treino. O endpoint precisa dar o
# MAGIC mesmo código que a versão carregada do catálogo. Enquanto as tabelas forem as do treino, o código também é
# MAGIC igual ao que o quality gate mediu.

# COMMAND ----------

registrada = mlflow.pyfunc.load_model(f"models:/{config.MODELO}/{versao}")
digitais = {
    "endpoint": impressao_digital(endpoint.prever(api, entradas)),
    "versao_do_catalogo": impressao_digital(registrada.predict(entradas)),
    "quality_gate": servida.tags.get("impressao_digital"),
}
display(pd.DataFrame([{"origem": origem, "impressao_digital": codigo} for origem, codigo in digitais.items()]))
igual_ao_catalogo = digitais["endpoint"] == digitais["versao_do_catalogo"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Tempo de resposta
# MAGIC
# MAGIC Do pedido até a resposta, medido daqui. Um aluno por chamada, 20 vezes, e os pares de treino de uma vez,
# MAGIC 3 vezes. Com o endpoint desligado, a primeira chamada esperaria ele voltar.

# COMMAND ----------

tempos = pd.concat([
    endpoint.medir_tempo(api, exemplo.head(1), 20).to_frame().assign(chamada="1 aluno"),
    endpoint.medir_tempo(api, entradas, 3).to_frame().assign(chamada=f"{len(entradas)} alunos"),
])
resumo = tempos.groupby("chamada", sort=False)["segundos"].agg(vezes="count", mediana="median", maximo="max").reset_index()
display(resumo.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Registro no MLflow

# COMMAND ----------

experimento.preparar()
mediana = resumo.set_index("chamada")["mediana"]
run_do_teste = experimento.registrar_teste_do_endpoint(
    nome=f"Endpoint {config.ENDPOINT}, versão {versao}",
    etiquetas={
        "endpoint": config.ENDPOINT, "versao_modelo": str(versao), "run_modelo": servida.run_id, "git_commit": commit, "id_execucao": id_execucao,
        "impressao_digital": digitais["endpoint"], "igual_ao_catalogo": str(igual_ao_catalogo).lower(),
    },
    medidas={
        "falhas_no_contrato": int((~casos["passou"]).sum()), "segundos_primeira_chamada": primeira,
        "segundos_mediana_1_aluno": mediana["1 aluno"], "segundos_mediana_lote": mediana[f"{len(entradas)} alunos"],
    },
    artefatos={"exemplo": exemplo.join(resposta), "contrato": casos, "tempos": tempos, "impressoes_digitais": pd.DataFrame([digitais])},
)
print("Run do teste do endpoint:", run_do_teste)

if not casos["passou"].all():
    raise RuntimeError("O endpoint não seguiu o contrato")
if not igual_ao_catalogo:
    raise RuntimeError("O endpoint não responde igual à versão registrada")

# COMMAND ----------

dbutils.notebook.exit(json.dumps({
    "endpoint": config.ENDPOINT, "versao": versao, "run_teste": run_do_teste, "impressao_digital": digitais["endpoint"],
    "igual_ao_gate": digitais["endpoint"] == digitais["quality_gate"], "segundos_mediana_1_aluno": round(float(mediana["1 aluno"]), 3),
}))
