# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 05 · Features
# MAGIC
# MAGIC Monta a tabela `features_alunos`, com uma linha por aluno e ano. Dela saem as entradas do treino, do
# MAGIC teste e da previsão para 2026.
# MAGIC
# MAGIC O modelo usa quatro features:
# MAGIC
# MAGIC - IDA, IEG e IPV, em pontos acima ou abaixo da média do ano;
# MAGIC - anos de atraso, que é a idade que o aluno completa no ano menos a idade esperada para a fase dele.
# MAGIC
# MAGIC A tabela guarda os três indicadores com uma casa decimal, sem descontar a média. Quem desconta é o
# MAGIC modelo, que leva as médias de cada ano junto. Assim a conta é a mesma no treino, com a base inteira, e
# MAGIC no endpoint, com um aluno por vez. O que é aprendido com os alunos, como a padronização, também fica
# MAGIC dentro do modelo e sai só da parte de treino.
# MAGIC
# MAGIC As escolhas estão explicadas em `docs/features.md`.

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

from src import config, delta, features, selecao

dbutils.widgets.text("id_execucao", "manual")
print("Execução:", dbutils.widgets.get("id_execucao"))

# COMMAND ----------

prepared = spark.table(config.TABELAS["prepared"]).toPandas()
pares_alvo = spark.table(config.TABELAS["pares"]).toPandas()

tabela = features.tabela(prepared)
print(f"{len(tabela)} linhas, {tabela['id_aluno'].nunique()} alunos")

so_treino = pares_alvo[pares_alvo["conjunto"] == "treino"].reset_index(drop=True)
treino = features.juntar_aos_pares(so_treino, tabela)
medias = features.medias_do_ano(tabela)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Conferência contra vazamento
# MAGIC
# MAGIC Todas as contagens precisam dar zero. Com qualquer problema, o job para antes de gravar.
# MAGIC
# MAGIC Duas conferências refazem a tabela de outro jeito e comparam linha a linha. Uma apaga os anos
# MAGIC seguintes da base e monta cada ano de novo, o que mostra que nenhuma linha usa informação do futuro.
# MAGIC A outra calcula um aluno por vez, o que mostra que nenhuma linha depende dos outros alunos.
# MAGIC
# MAGIC As duas últimas usam só os pares de treino e procuram uma feature boa demais: uma que sozinha
# MAGIC entregue o alvo, ou que entregue o ano de onde o par saiu.

# COMMAND ----------

sinais = selecao.sinais_de_vazamento(treino, medias)
problemas = {**features.conferir(tabela, prepared, pares_alvo), **selecao.conferir(sinais)}
for conferencia, quantos in problemas.items():
    print(f"{quantos:5d}  {conferencia}")
if any(problemas.values()):
    raise RuntimeError(f"Features com problema; a tabela não foi atualizada: {problemas}")

# COMMAND ----------

delta.gravar(
    spark, tabela, features.COLUNAS, config.TABELAS["features"],
    "Entradas e features do modelo, uma linha por aluno e ano, só com informação do próprio ano. "
    "O alvo fica na pares_alvo, que se junta a esta tabela por id_aluno e ano.",
)
delta.definir_chave(spark, config.TABELAS["features"], features.CHAVE)

# COMMAND ----------

display(spark.sql(f"""
    SELECT ano,
           count(*) AS alunos,
           round(avg(ida), 2) AS ida,
           round(avg(ieg), 2) AS ieg,
           round(avg(ipv), 2) AS ipv,
           round(avg(anos_atraso), 2) AS anos_atraso,
           min(anos_atraso) AS menor_atraso,
           max(anos_atraso) AS maior_atraso
    FROM {config.TABELAS["features"]}
    GROUP BY ano
    ORDER BY ano
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Atraso e Quartzo no ano seguinte
# MAGIC
# MAGIC O treino junta as duas tabelas pela chave: o alvo vem da `pares_alvo`, e as entradas, da
# MAGIC `features_alunos`. Nos pares de treino, a taxa de Quartzo cresce com os anos de atraso.

# COMMAND ----------

display(spark.sql(f"""
    SELECT CASE WHEN f.anos_atraso <= 0.5 THEN 'a) até 0,5'
                WHEN f.anos_atraso <= 1.5 THEN 'b) 1 a 1,5'
                WHEN f.anos_atraso <= 2.5 THEN 'c) 2 a 2,5'
                ELSE 'd) 3 ou mais' END AS anos_de_atraso,
           count(*) AS pares,
           sum(p.alvo) AS em_quartzo_no_ano_seguinte,
           round(100 * avg(p.alvo), 1) AS porcentagem
    FROM {config.TABELAS["pares"]} p
    JOIN {config.TABELAS["features"]} f ON p.id_aluno = f.id_aluno AND p.ano = f.ano
    WHERE p.conjunto = 'treino'
    GROUP BY 1
    ORDER BY 1
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Contrato de entrada
# MAGIC
# MAGIC São os seis campos que o modelo recebe. `features.problemas` confere cada linha e devolve, em texto,
# MAGIC o que está errado. O endpoint vai usar a mesma função para recusar entrada inválida.
# MAGIC
# MAGIC O ano vai só até 2025 porque o modelo compara o aluno com a média do ano dele. Quando sair a PEDE de
# MAGIC 2026, a média nova entra com um novo treino.

# COMMAND ----------

contrato = pd.DataFrame(features.CONTRATO, columns=["campo", "tipo", "mínimo", "máximo", "descrição"])
display(contrato.astype({"mínimo": "float64", "máximo": "float64"}))

exemplos = pd.DataFrame([
    {"ano": 2025, "idade": 12, "fase": 5, "ida": 6.5, "ieg": 8.0, "ipv": 7.2},
    {"ano": 2025, "idade": 12, "fase": 5, "ida": 65.0, "ieg": None, "ipv": 7.2},
    {"ano": 2025, "idade": 7, "fase": 10, "ida": 6.5, "ieg": 8.0, "ipv": 7.2},
])
display(exemplos.assign(problemas=features.problemas(exemplos).replace("", "nenhum")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Por que descontar a média do ano
# MAGIC
# MAGIC A régua dos indicadores muda de um ano para outro: a média do IEG, por exemplo, foi de 7,9 em 2022 e
# MAGIC de 8,7 em 2023. Um modelo treinado com as notas de 2022 acha que a turma de 2023 inteira melhorou e
# MAGIC prevê um risco baixo demais.
# MAGIC
# MAGIC A tabela compara as duas formas com dois modelos simples. O `risco_medio_ano_seguinte` deveria ficar
# MAGIC perto da `taxa_observada_ano_seguinte`. No Brier, quanto menor, melhor.

# COMMAND ----------

display(medias.reset_index())
display(selecao.comparar_formas(treino, medias).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Por que estas quatro features
# MAGIC
# MAGIC Cada conjunto de colunas passa pelas duas validações, com dois modelos simples (uma regressão
# MAGIC logística e um de árvores). A tabela traz a média dos dois. Só entram os pares de treino.
# MAGIC
# MAGIC - Por aluno: cinco partes, sempre avaliando alunos que o modelo não viu, com a divisão sorteada cinco
# MAGIC   vezes. A medida é feita dentro de cada ano de origem, e depois vem a média.
# MAGIC - Ano seguinte: treina nos pares que saem de 2022 e avalia nos que saem de 2023.

# COMMAND ----------

comparacao = selecao.comparar(treino, medias)
display(comparacao[[c for c in comparacao.columns if not c.startswith("dif_")]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC Com 126 casos, diferenças pequenas podem ser acaso. Para saber quais importam, sorteio os alunos de
# MAGIC novo mil vezes e refaço a conta. A tabela abaixo traz a diferença de PR-AUC de cada conjunto para o
# MAGIC escolhido e o intervalo em que ela cai em 95% dos sorteios. Quando o intervalo passa por zero, não dá
# MAGIC para dizer qual dos dois é melhor.

# COMMAND ----------

display(comparacao[["conjunto"] + [c for c in comparacao.columns if c.startswith("dif_")]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## O que cada coluna entrega sozinha
# MAGIC
# MAGIC A AUC do ano mostra o quanto uma coluna, sozinha, permite adivinhar de que ano veio o par. Em 0,5 ela
# MAGIC não diz nada. O IPS chega perto de 1, porque a mesma nota tem decimais diferentes em cada ano. Um
# MAGIC modelo com IPS aprende a taxa de Quartzo de cada ano, e isso não serve para um ano novo.

# COMMAND ----------

display(sinais.round(3))

# COMMAND ----------

import json

escolhido = comparacao.set_index("conjunto").loc[selecao.ESCOLHIDO]
resumo = {
    "linhas": {str(ano): int(n) for ano, n in tabela.groupby("ano").size().items()},
    "pr_auc_por_aluno": round(float(escolhido["pr_auc_por_aluno"]), 3),
    "pr_auc_ano_seguinte": round(float(escolhido["pr_auc_ano_seguinte"]), 3),
}
dbutils.notebook.exit(json.dumps(resumo))
