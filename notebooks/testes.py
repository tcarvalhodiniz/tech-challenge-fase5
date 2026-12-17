# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # Testes na Databricks
# MAGIC
# MAGIC Roda a suíte do pytest no mesmo ambiente serverless dos jobs, com o MLflow instalado. Assim rodam também os
# MAGIC testes do registro no MLflow e no Unity Catalog, que no computador são pulados quando o MLflow não está
# MAGIC instalado.
# MAGIC
# MAGIC Dois grupos ficam de fora aqui: os testes com a planilha real, porque a planilha não vai para o workspace, e
# MAGIC os da tela do app, porque o Streamlit não faz parte do ambiente dos jobs. O motivo de cada um aparece no fim.

# COMMAND ----------

# MAGIC %pip install --quiet "mlflow==2.22.0" "pytest==8.3.5" "openpyxl==3.1.5"

# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------

import contextlib
import io
import json
import os
import re
import sys

sys.dont_write_bytecode = True  # sem __pycache__ nas pastas do workspace

# Sobe pelas pastas até achar a raiz do repositório, onde ficam src e tests
raiz = os.getcwd()
while raiz != "/" and not os.path.isdir(os.path.join(raiz, "src")):
    raiz = os.path.dirname(raiz)
os.chdir(raiz)
if raiz not in sys.path:
    sys.path.insert(0, raiz)

import pytest

saida = io.StringIO()
with contextlib.redirect_stdout(saida), contextlib.redirect_stderr(saida):
    codigo = pytest.main(["-q", "-rs", "-p", "no:cacheprovider", "tests"])
texto = re.sub(r"\x1b\[[0-9;]*m", "", saida.getvalue())
resumo = texto.strip().splitlines()[-1]
print(texto[-6000:])

# COMMAND ----------

if codigo != 0:
    raise RuntimeError(f"Os testes falharam: {resumo}")
dbutils.notebook.exit(json.dumps({"resumo": resumo, "python": sys.version.split()[0]}, ensure_ascii=False))
