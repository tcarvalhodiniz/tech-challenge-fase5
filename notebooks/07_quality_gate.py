# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 07 · Quality gate
# MAGIC
# MAGIC Mede o modelo escolhido no treino com os pares de teste e decide se ele pode ser registrado.
# MAGIC
# MAGIC Os limites foram definidos antes do treino e estão em `docs/problema.md`. Os pares de teste saem de 2024,
# MAGIC e nenhuma etapa anterior usou esses pares para escolher alguma coisa. Eles servem para um modelo só:
# MAGIC quem mede um segundo modelo depois de ver o resultado do primeiro passa a escolher pelo teste.
# MAGIC
# MAGIC O resultado está explicado em `docs/quality_gate.md`.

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
import warnings
from datetime import datetime, timezone

# Aviso sobre campo vazio em coluna de inteiros. Nos pares de teste, nenhuma coluna de inteiros tem campo vazio
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer column")

import mlflow

from src import config, contrato, delta, diagnostico, experimento, features, graficos_treino, quality_gate
from src.modelo import impressao_digital

dbutils.widgets.text("id_execucao", "manual")
dbutils.widgets.text("commit", "desconhecido")
dbutils.widgets.text("run_treino", "")  # vazio usa o último treino que terminou
id_execucao, commit = dbutils.widgets.get("id_execucao"), dbutils.widgets.get("commit")
print("Execução:", id_execucao, "| commit:", commit)

# COMMAND ----------

# MAGIC %md
# MAGIC ## O modelo
# MAGIC
# MAGIC Vem do run que o treino marcou como escolhido. Antes de medir, confiro a impressão digital, que é um
# MAGIC código das chances previstas para os pares de treino. Se o modelo ou os dados tivessem mudado depois do
# MAGIC treino, o código seria outro.

# COMMAND ----------

experimento.preparar()
run_do_treino, run_do_modelo = experimento.treino_para_avaliar(dbutils.widgets.get("run_treino"))
id_do_modelo = run_do_modelo.info.run_id
modelo = mlflow.pyfunc.load_model(f"runs:/{id_do_modelo}/{experimento.ARTEFATO}")
print(f"{run_do_treino.info.run_name}: {run_do_modelo.info.run_name}, com {run_do_modelo.data.params}")

TABELA_PARES, TABELA_FEATURES = config.TABELAS["pares"], config.TABELAS["features"]
tabela = spark.table(TABELA_FEATURES).toPandas()
treino = features.juntar_aos_pares(spark.table(TABELA_PARES).where("conjunto = 'treino'").toPandas(), tabela)

digital = impressao_digital(modelo.predict(treino[features.ENTRADAS].astype("float64")))
if digital != run_do_modelo.data.tags.get("impressao_digital"):
    raise RuntimeError("O modelo ou os dados mudaram depois do treino. Rode o job treino de novo.")
print("Impressão digital:", digital)

# COMMAND ----------

# MAGIC %md
# MAGIC ## O uso do teste
# MAGIC
# MAGIC Cada medida fica na tabela `quality_gate`. Se outro modelo já foi medido neste teste, o notebook para aqui.

# COMMAND ----------

TABELA_GATE = config.TABELAS["gate"]
if spark.catalog.tableExists(TABELA_GATE):
    historico = spark.table(TABELA_GATE).toPandas()
    quality_gate.conferir_uso_do_teste(historico, digital)
    print(f"{historico['id_execucao'].nunique()} medidas anteriores, todas deste mesmo modelo")
else:
    print("Primeira medida neste teste")

# COMMAND ----------

# MAGIC %md
# MAGIC ## A medida
# MAGIC
# MAGIC Uma linha por critério. O modelo só é aprovado se passar em todos.
# MAGIC
# MAGIC O contrato entra como critério: o modelo precisa responder a todos os pares de teste, com chance de 0 a
# MAGIC 1, e recusar cinco entradas com erro, dizendo o motivo.

# COMMAND ----------

versao_dos_pares = experimento.versao_da_tabela(spark, TABELA_PARES)
so_teste = spark.table(TABELA_PARES).where("conjunto = 'teste'").toPandas()
teste = features.juntar_aos_pares(so_teste, tabela)
entradas = teste[features.ENTRADAS].astype("float64")
risco = modelo.predict(entradas)["probabilidade"].to_numpy()
print(f"{len(teste)} pares que saem de {config.ANO_TESTE}, com {teste['alvo'].sum()} casos de Quartzo")

casos_do_contrato = contrato.conferir(modelo.predict, entradas)
criterios = quality_gate.medir(teste, risco, treino["alvo"].mean(), casos_do_contrato)
decisao = quality_gate.decidir(criterios)

medido_em = datetime.now(timezone.utc).replace(microsecond=0)
medida = quality_gate.registros(criterios, id_execucao, medido_em, id_do_modelo, digital)
delta.gravar(
    spark, medida, quality_gate.COLUNAS, TABELA_GATE,
    "Medidas do quality gate, com uma linha por critério. O modelo só é registrado quando passa em todos", modo="append",
)
display(criterios.round(3))
print("Decisão:", decisao)

# COMMAND ----------

display(casos_do_contrato)

# COMMAND ----------

# MAGIC %md
# MAGIC ## O que o teste mostra além dos critérios
# MAGIC
# MAGIC Daqui para baixo nada muda a decisão. Primeiro, a comparação com a regra simples, com o intervalo de 95% do
# MAGIC ganho e do recall. Uma parte dos alunos do teste também está no treino, com dados de anos anteriores, então
# MAGIC separo quem o modelo já conhecia de quem ele nunca viu.

# COMMAND ----------

comparacao = quality_gate.comparar_com_a_regra(teste, risco, treino["id_aluno"])
display(comparacao.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC As duas listas lado a lado: quem entra nas duas, quem entra em uma só e quantos chegaram a Quartzo.

# COMMAND ----------

listas = quality_gate.comparar_listas(teste, risco)
display(listas.astype({"lista": str}).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC O tamanho da lista, com o modelo e com a regra simples.

# COMMAND ----------

ORIGEM = f"Pares de teste, com alunos de {config.ANO_TESTE} e a pedra de {config.ANO_TESTE + 1}"
tamanhos = diagnostico.tamanhos_da_lista(teste, risco)
display(tamanhos.round(3))
figura_da_lista = graficos_treino.tamanho_da_lista(tamanhos, ORIGEM)
display(figura_da_lista)

# COMMAND ----------

# MAGIC %md
# MAGIC A chance prevista e a parte dos alunos que chegou a Quartzo, por faixa e em grupos de risco.

# COMMAND ----------

calibracao, faixas = diagnostico.calibracao(teste, risco), diagnostico.por_faixa(teste, risco)
display(faixas.astype({"faixa": str}).round(3))
display(calibracao.astype({"grupo": str}).round(3))
figura_da_calibracao = graficos_treino.calibracao(calibracao, ORIGEM)
display(figura_da_calibracao)

# COMMAND ----------

# MAGIC %md
# MAGIC O resultado em cada grupo de alunos. Para meninas e meninos, mostro também o recall com uma lista de 20%
# MAGIC para cada grupo e com a regra simples.

# COMMAND ----------

grupos, generos = diagnostico.por_grupo(teste, risco), diagnostico.listas_por_genero(teste, risco)
display(grupos.round(3))
display(generos.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC Quem a lista pegou e quem ficou de fora, com a média dos indicadores em cada situação.

# COMMAND ----------

erros = diagnostico.perfil_dos_erros(teste, risco)
display(erros.astype({"situacao": str}).round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Registro no MLflow
# MAGIC
# MAGIC A medida vira um run no mesmo experimento do treino, e a decisão fica anotada no run do modelo.

# COMMAND ----------

run_do_gate = experimento.registrar_gate(
    criterios, decisao, id_do_modelo, nome=f"Quality gate {id_execucao}",
    dados=[experimento.origem(so_teste, TABELA_PARES, versao_dos_pares, alvo="alvo")],
    etiquetas={"git_commit": commit, "id_execucao": id_execucao, "run_treino": run_do_treino.info.run_id, "impressao_digital": digital},
    medidas=comparacao.iloc[0].drop("grupo").to_dict(),
    artefatos={
        "contrato": casos_do_contrato, "comparacao_com_a_regra": comparacao, "comparacao_das_listas": listas, "tamanho_da_lista": tamanhos,
        "calibracao": calibracao, "faixas": faixas, "grupos": grupos, "generos": generos, "erros": erros,
        "lista_no_teste": figura_da_lista, "calibracao_no_teste": figura_da_calibracao,
    },
)
print("Run do quality gate:", run_do_gate)

# COMMAND ----------

dbutils.jobs.taskValues.set(key="decisao", value=decisao)
dbutils.notebook.exit(json.dumps({
    "decisao": decisao, "run_treino": run_do_treino.info.run_id, "run_modelo": id_do_modelo, "run_quality_gate": run_do_gate, "impressao_digital": digital,
    "criterios": {linha["criterio"]: [round(linha["valor"], 3), bool(linha["passou"])] for _, linha in criterios.iterrows()},
}))
