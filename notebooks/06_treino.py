# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 06 · Treino
# MAGIC
# MAGIC Compara dois baselines e cinco modelos candidatos, escolhe um e registra tudo no MLflow.
# MAGIC
# MAGIC Só entram os pares de treino, que saem de 2022 e de 2023. Os pares de teste, que saem de 2024, não são
# MAGIC lidos aqui. Eles ficam para o quality gate.
# MAGIC
# MAGIC As escolhas estão explicadas em `docs/treino.md`.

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

# Aviso sobre campo vazio em coluna de inteiros. Nas tabelas do treino, nenhuma coluna de inteiros tem campo vazio
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer column")

import mlflow

from src import config, contrato, diagnostico, experimento, features, graficos_treino, treino
from src.modelo import RiscoDeQuartzo, impressao_digital

dbutils.widgets.text("id_execucao", "manual")
dbutils.widgets.text("commit", "desconhecido")
id_execucao, commit = dbutils.widgets.get("id_execucao"), dbutils.widgets.get("commit")
print("Execução:", id_execucao, "| commit:", commit)

# COMMAND ----------

TABELA_PARES, TABELA_FEATURES = config.TABELAS["pares"], config.TABELAS["features"]
versoes = {nome: experimento.versao_da_tabela(spark, nome) for nome in (TABELA_PARES, TABELA_FEATURES)}

so_treino = spark.table(TABELA_PARES).where("conjunto = 'treino'").toPandas()
tabela = spark.table(TABELA_FEATURES).toPandas()

pares = features.juntar_aos_pares(so_treino, tabela)
medias = features.medias_do_ano(tabela)
X = features.para_o_modelo(pares, medias)
print(f"{len(pares)} pares, {pares['id_aluno'].nunique()} alunos, {pares['alvo'].sum()} casos de Quartzo | versões: {versoes}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Comparação
# MAGIC
# MAGIC Os dois baselines são a mesma chance para todos (a taxa do treino) e a regra simples, que ordena os
# MAGIC alunos pelo menor INDE. A regra não precisa de modelo nenhum, então um candidato só vale a pena se
# MAGIC ganhar dela.
# MAGIC
# MAGIC Cada combinação de hiperparâmetros passa pelas duas validações: alunos que o modelo não viu e ano
# MAGIC seguinte. A métrica principal é a PR-AUC, porque os casos são poucos (cerca de 10%) e o que importa é
# MAGIC quem fica no topo da lista.

# COMMAND ----------

comparacao = treino.comparar(X, pares)
modelos = comparacao.modelos
com_titulo = modelos.assign(modelo=modelos["modelo"].map(treino.TITULOS))
principais = [
    "modelo", "pr_auc_por_aluno", "pr_auc_ano_seguinte", "recall_por_aluno", "recall_ano_seguinte", "precisao_por_aluno",
    "precisao_ano_seguinte", "brier_por_aluno", "brier_ano_seguinte", "risco_medio_ano_seguinte",
]
display(com_titulo[principais].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC Ganho de PR-AUC sobre a regra simples e distância para o melhor candidato, com o intervalo de 95%.
# MAGIC Quando o intervalo da distância passa por zero, os dois modelos empatam.

# COMMAND ----------

display(com_titulo[["modelo"] + [c for c in modelos.columns if c.startswith(("ganho_", "distancia_"))]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escolha
# MAGIC
# MAGIC Fica o candidato mais simples entre os que ganham da regra simples nas duas validações e empatam com o
# MAGIC melhor. Os candidatos estão em ordem, do mais simples para o mais complexo.

# COMMAND ----------

escolhido = treino.escolher(modelos)
print(f"Escolhido: {treino.TITULOS[escolhido]}, com {comparacao.parametros[escolhido]}")
figura_da_comparacao = graficos_treino.ganho_sobre_a_regra(modelos, escolhido)
display(figura_da_comparacao)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Como o modelo escolhido acerta e erra
# MAGIC
# MAGIC Todas as contas abaixo usam previsões para alunos que estavam fora do treino, com uma lista por ano.
# MAGIC
# MAGIC Começo pelo tamanho da lista. Uma lista maior pega mais casos, mas leva a equipe a conversar com mais
# MAGIC alunos que não chegariam a Quartzo.

# COMMAND ----------

risco = diagnostico.risco_fora_do_treino(comparacao.previsoes[escolhido])
tamanhos = diagnostico.tamanhos_da_lista(pares, risco)
display(tamanhos.round(3))
figura_da_lista = graficos_treino.tamanho_da_lista(tamanhos)
display(figura_da_lista)

# COMMAND ----------

# MAGIC %md
# MAGIC O modelo também precisa acertar o nível do risco, porque a equipe vai ler a chance de cada aluno. Na
# MAGIC tabela, `previsto` é o risco médio do grupo e `observado` é a parte que chegou a Quartzo.

# COMMAND ----------

calibracao, faixas = diagnostico.calibracao(pares, risco), diagnostico.por_faixa(pares, risco)
display(faixas.astype({"faixa": str}).round(3))
display(calibracao.astype({"grupo": str}).round(3))
figura_da_calibracao = graficos_treino.calibracao(calibracao)
display(figura_da_calibracao)

# COMMAND ----------

# MAGIC %md
# MAGIC Desempenho em cada grupo de alunos. O `recall` é a parte dos casos do grupo que entrou na lista. Com
# MAGIC poucos casos, o intervalo é largo e o número do grupo diz pouco.

# COMMAND ----------

grupos = diagnostico.por_grupo(pares, risco)
display(grupos.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC Meninas e meninos de perto: o recall com uma lista só, com uma lista de 20% para cada grupo e com a
# MAGIC regra simples.

# COMMAND ----------

generos = diagnostico.listas_por_genero(pares, risco)
display(generos.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC Quem são os casos que ficam fora da lista: a média dos indicadores no ano de origem e o INDE no ano
# MAGIC seguinte (`inde_destino`).

# COMMAND ----------

erros = diagnostico.perfil_dos_erros(pares, risco)
display(erros.astype({"situacao": str}).round(2))

# COMMAND ----------

tabelas = {"tamanho_da_lista": tamanhos, "calibracao": calibracao, "faixas": faixas, "grupos": grupos, "generos": generos, "erros": erros}
figuras = {"tamanho_da_lista": figura_da_lista, "calibracao": figura_da_calibracao}

if escolhido == "regressao_logistica":  # só o modelo linear tem um peso por feature
    criar = next(c.criar for c in treino.CANDIDATOS if c.nome == escolhido)
    pesos = diagnostico.pesos_das_features(lambda: criar(**comparacao.parametros[escolhido]), X, pares)
    tabelas["peso_das_features"], figuras["peso_das_features"] = pesos, graficos_treino.peso_das_features(pesos)
    display(pesos.round(2))
    display(figuras["peso_das_features"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Registro no MLflow
# MAGIC
# MAGIC Cada candidato é treinado de novo com todos os pares de treino e vai para um run próprio, com
# MAGIC hiperparâmetros, métricas e o modelo pronto para uso. O run principal guarda o que é comum: as versões
# MAGIC das tabelas, o commit do código, a comparação e o id do run escolhido.

# COMMAND ----------

experimento.preparar()
treinados = {c.nome: treino.treinar(c.nome, comparacao.parametros[c.nome], X, pares) for c in treino.CANDIDATOS}
ids = experimento.registrar(
    comparacao, escolhido, treinados, medias, experimento.parametros_do_treino(pares, versoes), nome=f"Treino {id_execucao}",
    dados=[
        experimento.origem(so_treino, TABELA_PARES, versoes[TABELA_PARES], alvo="alvo"),
        experimento.origem(tabela, TABELA_FEATURES, versoes[TABELA_FEATURES]),
    ],
    etiquetas={"git_commit": commit, "id_execucao": id_execucao},
    artefatos={"ganho_sobre_a_regra": figura_da_comparacao},
    artefatos_do_escolhido={**{f"analise_{nome}": t for nome, t in tabelas.items()}, **figuras},
)
for nome, id_do_run in ids.items():
    print(f"{id_do_run}  {treino.TITULOS.get(nome, 'Run principal')}{'  (escolhido)' if nome == escolhido else ''}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Teste do modelo gravado
# MAGIC
# MAGIC Carrega o modelo escolhido a partir do run, como o endpoint vai fazer. Ele precisa prever o mesmo que o
# MAGIC modelo em memória.
# MAGIC
# MAGIC A impressão digital é um código das chances previstas para os pares de treino. O quality gate e o
# MAGIC registro calculam esse código de novo para conferir que estão com o mesmo modelo.

# COMMAND ----------

gravado = mlflow.pyfunc.load_model(f"runs:/{ids[escolhido]}/{experimento.ARTEFATO}")
entradas = pares[features.ENTRADAS].astype("float64")
digital = impressao_digital(gravado.predict(entradas))
if digital != impressao_digital(RiscoDeQuartzo(treinados[escolhido], medias).prever(entradas)):
    raise RuntimeError("O modelo gravado não prevê o mesmo que o modelo treinado")
mlflow.MlflowClient().set_tag(ids[escolhido], "impressao_digital", digital)
print("Impressão digital:", digital)

exemplo = contrato.exemplo()
display(exemplo.join(gravado.predict(exemplo)).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC O modelo também precisa recusar entradas com erro e dizer o motivo.

# COMMAND ----------

casos = contrato.conferir(gravado.predict, entradas)
display(casos)
if not casos["passou"].all():
    raise RuntimeError("O modelo gravado não seguiu o contrato")

# COMMAND ----------

medidas = modelos.set_index("modelo").loc[escolhido]
dbutils.jobs.taskValues.set(key="run_escolhido", value=ids[escolhido])
dbutils.notebook.exit(json.dumps({
    "escolhido": escolhido, "parametros": comparacao.parametros[escolhido], "run_principal": ids["treino"], "run_escolhido": ids[escolhido],
    "pr_auc_por_aluno": round(float(medidas["pr_auc_por_aluno"]), 3), "pr_auc_ano_seguinte": round(float(medidas["pr_auc_ano_seguinte"]), 3),
}))
