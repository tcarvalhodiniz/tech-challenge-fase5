# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 03 · Alvo e pares de anos
# MAGIC
# MAGIC Monta a tabela `pares_alvo`, que o modelo vai usar. Cada linha é um par: um aluno em um ano, com
# MAGIC os indicadores desse ano (origem), e a pedra dele no ano seguinte (destino). O alvo é 1 se a pedra
# MAGIC do ano seguinte for Quartzo.
# MAGIC
# MAGIC Duas regras decidem quem entra:
# MAGIC
# MAGIC - o aluno tem INDE no ano de origem e pedra no ano seguinte;
# MAGIC - universitários, formados e Casa Mágica ficam fora, porque não têm INDE ou têm um INDE calculado
# MAGIC   com outra fórmula.
# MAGIC
# MAGIC O RA recomeça em 2025. O aluno de 2025 é ligado ao de 2024 pelo gênero, pela data de nascimento e
# MAGIC pelo INDE de 2024, que aparece nas duas abas. A partir daqui cada aluno tem um `id_aluno` que vale
# MAGIC para os quatro anos e usa o número do RA. A data de nascimento não segue adiante.
# MAGIC
# MAGIC A definição completa do problema está em `docs/problema.md`.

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

from src import config, delta, pares

dbutils.widgets.text("id_execucao", "manual")
print("Execução:", dbutils.widgets.get("id_execucao"))

# COMMAND ----------

prepared = spark.table(config.TABELAS["prepared"]).toPandas()
tabela, funil = pares.montar_pares(prepared)
print(f"{len(tabela)} pares, {int(tabela['alvo'].sum())} com Quartzo no ano seguinte")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conferência
# MAGIC
# MAGIC Todas as contagens precisam dar zero. A última usa uma informação que veio pronta na planilha: a
# MAGIC aba de cada ano registra o INDE do ano anterior, e ele tem de ser igual ao INDE da origem do par.
# MAGIC Se a ligação entre os anos estivesse errada para algum aluno, ela apareceria aqui. Com qualquer
# MAGIC problema, o job para antes de gravar.

# COMMAND ----------

problemas = pares.conferir(tabela, prepared)
for conferencia, quantos in problemas.items():
    print(f"{quantos:5d}  {conferencia}")
if any(problemas.values()):
    raise RuntimeError(f"Pares com problema; a tabela não foi atualizada: {problemas}")

# COMMAND ----------

delta.gravar(
    spark, tabela, pares.COLUNAS, config.TABELAS["pares"],
    "Pares de anos seguidos do mesmo aluno: indicadores do ano de origem e alvo (Quartzo no ano seguinte). "
    "As colunas a partir de ano_destino vêm do ano seguinte e não podem ser entrada do modelo.",
)
delta.gravar(
    spark, funil, pares.COLUNAS_FUNIL, config.TABELAS["funil"],
    "Quantos alunos restam em cada etapa da montagem dos pares, por ano de origem",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quem entra e quem fica de fora
# MAGIC
# MAGIC Cada linha aplica um filtro sobre a anterior. A maior perda é a de alunos que não aparecem na aba
# MAGIC do ano seguinte. O modelo só aprende com quem ficou, e por isso o resultado dele deve ser lido como
# MAGIC a chance de Quartzo se o aluno continuar no programa.

# COMMAND ----------

por_ano = funil.pivot(index=["ordem", "etapa"], columns="ano", values="alunos")
por_ano.columns = [f"{ano} → {ano + 1}" for ano in por_ano.columns]
display(por_ano.reset_index().drop(columns="ordem"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Treino e teste
# MAGIC
# MAGIC O treino usa os pares que saem de 2022 e de 2023, e o teste usa os que saem de 2024. Parte dos
# MAGIC alunos do teste já aparece no treino em anos anteriores, como vai acontecer no uso real. Por isso o
# MAGIC desempenho também será medido só com os alunos que o modelo nunca viu.

# COMMAND ----------

display(spark.sql(f"""
    WITH vistos AS (SELECT DISTINCT id_aluno FROM {config.TABELAS["pares"]} WHERE conjunto = 'treino')
    SELECT p.conjunto,
           count(*) AS pares,
           count(DISTINCT p.id_aluno) AS alunos,
           sum(p.alvo) AS em_quartzo_no_ano_seguinte,
           round(100 * avg(p.alvo), 1) AS porcentagem,
           count(DISTINCT CASE WHEN p.conjunto = 'teste' AND v.id_aluno IS NULL THEN p.id_aluno END) AS alunos_fora_do_treino
    FROM {config.TABELAS["pares"]} p
    LEFT JOIN vistos v ON p.id_aluno = v.id_aluno
    GROUP BY p.conjunto
    ORDER BY p.conjunto DESC
"""))

# COMMAND ----------

import json

contagem = tabela.groupby("conjunto")["alvo"].agg(["size", "sum"])
resumo = {conjunto: {"pares": int(linha["size"]), "quartzo": int(linha["sum"])} for conjunto, linha in contagem.iterrows()}
dbutils.notebook.exit(json.dumps(resumo))
