# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 01 · Ingestão da planilha da PEDE (camada raw)
# MAGIC
# MAGIC Leva a planilha do repositório público da FIAP para um Volume do Unity Catalog, confere o
# MAGIC hash do arquivo e grava uma tabela Delta por ano (`pede_raw_2022` a `pede_raw_2025`).
# MAGIC
# MAGIC - Cada aba é gravada como veio, com todas as células em texto. A padronização fica para o
# MAGIC   notebook seguinte, e assim a raw sempre permite voltar ao dado original.
# MAGIC - As colunas com nome de aluno e de avaliador saem aqui, antes de qualquer tabela. A aba
# MAGIC   de 2025 traz o primeiro nome real dos avaliadores.
# MAGIC - Cada coluna guarda no comentário o nome original da planilha, e cada linha guarda a linha
# MAGIC   de origem, o hash do arquivo e o id da execução do job.

# COMMAND ----------

# MAGIC %pip install -q openpyxl==3.1.5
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
# Recarrega o código do projeto se o notebook for rodado de novo na mesma sessão
for modulo in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[modulo]

import platform

import openpyxl
import pandas as pd

from src import config, delta, ingestao

dbutils.widgets.text("id_execucao", "manual")
id_execucao = dbutils.widgets.get("id_execucao")
print(f"Python {platform.python_version()} · pandas {pd.__version__} · openpyxl {openpyxl.__version__}")
print("Execução:", id_execucao)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Schema e Volume

# COMMAND ----------

spark.sql(
    f"CREATE SCHEMA IF NOT EXISTS {config.CATALOGO}.{config.SCHEMA} "
    "COMMENT 'Datathon Passos Mágicos: dados da PEDE, modelo de risco de Quartzo e inferências'"
)
spark.sql(
    f"CREATE VOLUME IF NOT EXISTS {config.CATALOGO}.{config.SCHEMA}.{config.VOLUME} "
    "COMMENT 'Arquivos de origem, como vieram da fonte'"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Planilha no Volume
# MAGIC
# MAGIC Se a planilha ainda não está no Volume, o notebook baixa do GitHub da FIAP. Se a Free Edition
# MAGIC bloquear o download, dá para enviar o arquivo pela CLI (o comando aparece na mensagem de erro)
# MAGIC e rodar de novo. Nos dois casos o hash é conferido antes de qualquer gravação.

# COMMAND ----------

import shutil
import tempfile
import urllib.request

destino = f"{config.CAMINHO_VOLUME}/{config.ARQUIVO_BASE}"


def conferir_hash(caminho: str) -> str:
    calculado = ingestao.sha256_arquivo(caminho)
    if calculado != config.SHA256_BASE:
        raise RuntimeError(
            f"O hash da planilha ({calculado}) é diferente do esperado ({config.SHA256_BASE}). "
            "As regras de padronização foram conferidas na versão esperada. Revise os dados antes "
            "de atualizar SHA256_BASE em src/config.py."
        )
    return calculado


if os.path.exists(destino):
    print("A planilha já está no Volume:", destino)
else:
    temporario = os.path.join(tempfile.mkdtemp(), config.ARQUIVO_BASE)
    try:
        with urllib.request.urlopen(config.URL_BASE, timeout=120) as resposta, open(temporario, "wb") as saida:
            shutil.copyfileobj(resposta, saida)
    except OSError as erro:
        raise RuntimeError(
            f"Não consegui baixar a planilha ({erro}). Envie o arquivo pela CLI e rode de novo: "
            f'databricks fs cp "{config.ARQUIVO_BASE}" "dbfs:{config.CAMINHO_VOLUME}/"'
        ) from erro
    conferir_hash(temporario)
    shutil.copyfile(temporario, destino)
    print("Planilha baixada do repositório da FIAP para", destino)

hash_arquivo = conferir_hash(destino)
print("Hash conferido:", hash_arquivo)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Uma tabela raw por ano

# COMMAND ----------

from datetime import datetime, timezone

ingerido_em = datetime.now(timezone.utc)
resumo = []
for ano in config.ANOS:
    planilha = ingestao.ler_aba(destino, ano)
    raw, colunas, descartadas = ingestao.montar_raw(planilha, ano, hash_arquivo, id_execucao, ingerido_em)
    tabela = config.TABELAS["raw"][ano]
    delta.gravar(
        spark, raw, colunas, tabela,
        f"Aba {config.ABAS[ano]} da planilha da PEDE como veio da fonte, com todas as colunas em texto. "
        "As colunas com nome de aluno e de avaliador foram descartadas na ingestão.",
    )
    resumo.append({
        "ano": ano,
        "tabela": tabela,
        "linhas": len(raw),
        "colunas_gravadas": len(colunas) - len(ingestao.COLUNAS_CONTROLE),
        "colunas_descartadas": ", ".join(descartadas),
    })

display(pd.DataFrame(resumo))

# COMMAND ----------

import json

dbutils.notebook.exit(json.dumps({"sha256": hash_arquivo, "linhas": {str(r["ano"]): r["linhas"] for r in resumo}}))
