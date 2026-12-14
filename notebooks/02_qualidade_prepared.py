# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 02 · Padronização e checagens de qualidade (camada prepared)
# MAGIC
# MAGIC Lê as quatro tabelas raw e monta a `pede_prepared`, com um registro por aluno e ano e as
# MAGIC mesmas colunas em todos os anos. Depois roda as checagens de qualidade.
# MAGIC
# MAGIC | Tipo | O que acontece com a linha |
# MAGIC |---|---|
# MAGIC | bloqueante | vai para `pede_quarentena` e não segue no pipeline |
# MAGIC | ajuste | o valor é corrigido e a correção fica registrada |
# MAGIC | aviso | a linha segue, e a contagem fica registrada |
# MAGIC | perfil | só medida: linhas, nulos por coluna e distribuição das pedras em cada ano |
# MAGIC
# MAGIC As checagens cobrem tipos, nulos, duplicidades, faixas plausíveis, a coerência do INDE com a
# MAGIC fórmula da PEDE e a distribuição das pedras, de onde vem o alvo. Todas as contagens vão para `qualidade_checagens`, com o id da execução do
# MAGIC job. Se mais de 2% das linhas cair na quarentena, o job para antes de atualizar a prepared.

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

import pandas as pd

from src import config, delta, preparacao, qualidade

dbutils.widgets.text("id_execucao", "manual")
id_execucao = dbutils.widgets.get("id_execucao")
print("Execução:", id_execucao)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Padronização
# MAGIC
# MAGIC As regras de cada ano estão em `src/preparacao.py` e descritas em `docs/dados.md`. As principais:
# MAGIC nomes de coluna diferentes em 2022, rótulos como "Agata" e "Ágata", fase em três formatos, datas
# MAGIC de nascimento de 2023 com dia e mês trocados e idades de 2023 gravadas como data.

# COMMAND ----------

partes, ajustes = [], []
for ano in config.ANOS:
    raw = spark.table(config.TABELAS["raw"][ano]).toPandas()
    preparada, ajustes_do_ano = preparacao.preparar_ano(raw, ano)
    partes.append(preparada)
    ajustes += ajustes_do_ano
    print(f"{ano}: {len(preparada)} linhas")

todas = pd.concat(partes, ignore_index=True)
todas, ajustes_de_escala = qualidade.ajustar_escala(todas)
ajustes += ajustes_de_escala
aprovadas, quarentena, checagens = qualidade.checar(todas)
print(f"Aprovadas: {len(aprovadas)} · quarentena: {len(quarentena)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gravação
# MAGIC
# MAGIC O registro das checagens e a quarentena são gravados antes da prepared. Assim, se o limite da
# MAGIC quarentena for ultrapassado, o problema fica registrado e a prepared continua na última versão boa.

# COMMAND ----------

from datetime import datetime, timezone

registro = pd.DataFrame(ajustes + checagens)
registro.insert(0, "id_execucao", id_execucao)
registro.insert(1, "executado_em", datetime.now(timezone.utc))
delta.gravar(
    spark, registro, qualidade.COLUNAS_CHECAGENS, config.TABELAS["checagens"],
    "Histórico das checagens de qualidade: uma linha por execução do job, ano e checagem",
    modo="append",
)
delta.gravar(
    spark, quarentena, preparacao.COLUNAS + [("motivo", "STRING", "Checagens bloqueantes em que a linha falhou")],
    config.TABELAS["quarentena"],
    "Linhas reprovadas nas checagens bloqueantes da última execução, com o motivo",
)

if qualidade.excede_limite(len(quarentena), len(todas)):
    raise RuntimeError(
        f"{len(quarentena)} de {len(todas)} linhas foram para a quarentena, acima do limite de "
        f"{qualidade.LIMITE_QUARENTENA:.0%}. A prepared não foi atualizada."
    )

delta.gravar(
    spark, aprovadas, preparacao.COLUNAS, config.TABELAS["prepared"],
    "Um registro por aluno e ano da PEDE (2022 a 2025), com colunas padronizadas e tipadas. "
    "Linhas reprovadas nas checagens ficam em pede_quarentena.",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Resultado das checagens

# COMMAND ----------

problemas = registro[(registro["tipo"] != "perfil") & (registro["linhas"] > 0)]
display(problemas[["ano", "checagem", "tipo", "linhas", "detalhe"]])

# COMMAND ----------

# MAGIC %md
# MAGIC Distribuição das pedras em cada ano. O alvo do modelo é estar em Quartzo no ano seguinte, então a
# MAGIC linha de Quartzo de 2023, 2024 e 2025 mostra a frequência do alvo em cada ano de destino.

# COMMAND ----------

pedras = registro[registro["checagem"].str.startswith("pedra:")]
distribuicao = pedras.pivot(index="checagem", columns="ano", values="linhas")
distribuicao.columns = [str(ano) for ano in distribuicao.columns]
display(distribuicao.reset_index().rename(columns={"checagem": "pedra"}))

# COMMAND ----------

display(spark.sql(f"""
    SELECT ano,
           count(*) AS alunos,
           count(inde) AS com_inde,
           sum(CASE WHEN pedra = 'Quartzo' THEN 1 ELSE 0 END) AS em_quartzo,
           round(avg(inde), 2) AS inde_medio
    FROM {config.TABELAS["prepared"]}
    GROUP BY ano
    ORDER BY ano
"""))

# COMMAND ----------

import json

resumo = {
    "aprovadas": len(aprovadas),
    "quarentena": len(quarentena),
    "linhas_ajustadas": int(registro.loc[registro["tipo"] == "ajuste", "linhas"].sum()),
    "linhas_com_aviso": int(registro.loc[registro["tipo"] == "aviso", "linhas"].sum()),
}
dbutils.notebook.exit(json.dumps(resumo))
