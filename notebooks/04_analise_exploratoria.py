# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
# MAGIC %md
# MAGIC # 04 · Análise exploratória
# MAGIC
# MAGIC Responde, com os dados, as perguntas que definem o modelo: quem fica no programa, quem chega a
# MAGIC Quartzo, quais indicadores ajudam a prever isso e o que muda de um ano para outro.
# MAGIC
# MAGIC Tudo que relaciona indicadores e alvo usa só os pares de treino (que saem de 2022 e de 2023). Do
# MAGIC teste, olho apenas a quantidade de pares, a frequência do alvo e a distribuição das entradas.
# MAGIC Assim, nenhuma decisão do modelo é tomada com base na resposta do teste.
# MAGIC
# MAGIC As conclusões estão em `docs/analise_exploratoria.md`. Este notebook não grava tabelas.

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

from src import analise, config, graficos, metricas
from src.preparacao import INDICADORES

prepared = spark.table(config.TABELAS["prepared"]).toPandas()
pares = spark.table(config.TABELAS["pares"]).toPandas()
treino = pares[pares["conjunto"] == "treino"].reset_index(drop=True)
teste = pares[pares["conjunto"] == "teste"].reset_index(drop=True)
print(f"Treino: {len(treino)} pares · teste: {len(teste)} pares")

figuras = graficos.todas(prepared, pares)
graficos.plt.close("all")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quem fica no programa
# MAGIC
# MAGIC O modelo só pode aprender com quem aparece em dois anos seguidos. A pergunta é se quem sai é
# MAGIC parecido com quem fica.

# COMMAND ----------

display(figuras["01_saida_por_pedra"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## De onde vêm os casos de Quartzo

# COMMAND ----------

display(figuras["02_transicao_de_pedras"])

# COMMAND ----------

casos = treino[treino["alvo"] == 1]
queda = (casos["inde"] - casos["inde_destino"]).median()
perto_do_corte = casos["inde_destino"].between(5.7, config.CORTE_QUARTZO, inclusive="left").mean()
ja_em_quartzo = (casos["pedra"] == "Quartzo").sum()
print(f"Casos de Quartzo no treino: {len(casos)}, dos quais {ja_em_quartzo} já estavam em Quartzo no ano de origem")
print(f"Queda mediana do INDE entre os casos: {queda:.2f} ponto")
print(f"Casos que terminam com INDE entre 5,7 e 6: {perto_do_corte:.0%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## O INDE de um ano para o outro

# COMMAND ----------

display(figuras["03_inde_do_ano_seguinte"])

# COMMAND ----------

regressoes = {"treino": treino, **{str(ano): grupo for ano, grupo in treino.groupby("ano")}}
display(pd.DataFrame([{"origem": nome, **analise.regressao_do_inde(grupo)} for nome, grupo in regressoes.items()]).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quais indicadores separam quem chega a Quartzo
# MAGIC
# MAGIC Para cada indicador, o teste de Mann-Whitney compara quem chega a Quartzo com quem não chega, em
# MAGIC cada ano de origem. Como são vários testes, os p-valores passam pela correção de Holm.

# COMMAND ----------

display(figuras["04_separacao_dos_indicadores"])

# COMMAND ----------

separacao = analise.separacao_dos_indicadores(treino, ["inde"] + INDICADORES)
display(separacao.sort_values(["ano", "auc"], ascending=[True, False]).round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Diferenças entre grupos
# MAGIC
# MAGIC Gênero e tipo de escola entram aqui para saber se a frequência do alvo muda entre os grupos. Isso
# MAGIC vai servir para conferir se o modelo erra mais com algum deles. O teste é o qui-quadrado, por ano de
# MAGIC origem, e o V de Cramér mede a força da associação.

# COMMAND ----------

display(figuras["05_taxa_por_grupo"])

# COMMAND ----------

associacao = analise.associacao_com_o_alvo(analise.com_grupos(treino), graficos.GRUPOS_COMPARADOS)
display(associacao.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## O que muda de um ano para outro
# MAGIC
# MAGIC O PSI compara a distribuição de cada indicador com a do primeiro ano em que ele existe. Até 0,1 é
# MAGIC estável, de 0,1 a 0,25 pede atenção e acima de 0,25 a distribuição mudou.

# COMMAND ----------

display(figuras["06_mudanca_de_escala"])

# COMMAND ----------

por_ano = analise.indicadores_por_ano(prepared)
tabela_psi = por_ano.pivot(index="indicador", columns="ano", values="psi")
tabela_psi.columns = [str(ano) for ano in tabela_psi.columns]
display(tabela_psi.round(2).reset_index())

# COMMAND ----------

entradas = INDICADORES + ["inde", "nota_mat", "nota_por", "idade", "defasagem"]
psi_do_teste = pd.DataFrame([{"entrada": c, "psi": analise.psi(treino[c], teste[c])} for c in entradas])
display(psi_do_teste.sort_values("psi", ascending=False).round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Perfis de alunos
# MAGIC
# MAGIC O k-means agrupa os alunos pela posição que ocupam no próprio ano em seis indicadores. O alvo não
# MAGIC entra no agrupamento; ele é olhado depois.

# COMMAND ----------

perfil = analise.perfis_de_alunos(treino)
resumo_perfis = analise.resumo_dos_perfis(treino, perfil)
display(figuras["07_perfis_de_alunos"])

# COMMAND ----------

# MAGIC %md
# MAGIC A silhueta mostra o quanto os grupos são separados: perto de 1, bem separados; perto de 0,
# MAGIC misturados. A segunda tabela cruza o perfil com a defasagem.

# COMMAND ----------

silhueta = analise.silhueta_por_numero_de_grupos(treino)
display(silhueta.round(3))

# COMMAND ----------

perfil_e_defasagem = analise.com_grupos(treino).assign(perfil=perfil)
for nome, grupo in perfil_e_defasagem.groupby("perfil"):
    print(nome)
    display(analise.taxa_por_grupo(grupo, "Defasagem").astype({"Defasagem": str}).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## O ponto de virada serviria como alvo?
# MAGIC
# MAGIC O registro de quem atingiu o ponto de virada (`Atingiu PV`) só existe na aba de 2022. Nela, todos os
# MAGIC que atingiram têm IPV maior que todos os que não atingiram, então dá para achar o corte usado. A
# MAGIC segunda tabela aplica o mesmo corte aos outros anos.

# COMMAND ----------

raw_2022 = spark.table(config.TABELAS["raw"][2022]).toPandas()
ponto_de_virada = raw_2022.assign(ipv=raw_2022["ipv"].astype(float)).groupby("atingiu_pv")["ipv"].agg(["size", "min", "max"])
display(ponto_de_virada.round(3).reset_index())

# COMMAND ----------

corte_ipv = ponto_de_virada.loc["Sim", "min"]
com_inde = prepared[prepared["inde"].notna()]
acima = (com_inde["ipv"] >= corte_ipv).groupby(com_inde["ano"]).mean()
display((100 * acima).round(1).rename("porcentagem_acima_do_corte").reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## A referência que o modelo precisa superar
# MAGIC
# MAGIC Sem modelo nenhum, a equipe poderia ordenar os alunos pelo INDE do ano, do menor para o maior, e
# MAGIC acompanhar os primeiros da lista. O modelo só se justifica se fizer melhor que isso.

# COMMAND ----------

linhas = []
for nome, grupo in [("2022", treino[treino["ano"] == 2022]), ("2023", treino[treino["ano"] == 2023]), ("treino", treino)]:
    linhas.append({"origem": nome, **metricas.desempenho_da_ordenacao(grupo["alvo"], metricas.risco_da_regra_simples(grupo))})
referencia = pd.DataFrame(linhas)
display(referencia.round(3))

# COMMAND ----------

import json

resumo = {
    "r2_do_inde": round(analise.regressao_do_inde(treino)["r2"], 3),
    "auc_do_inde": separacao[separacao["indicador"] == "inde"].set_index("ano")["auc"].round(3).to_dict(),
    "perfis": resumo_perfis[["alunos", "casos"]].astype(int).T.to_dict(),
    "corte_ipv": round(float(corte_ipv), 3),
    "regra_simples": referencia.set_index("origem")[["pr_auc", "recall_na_lista"]].round(3).T.to_dict(),
}
dbutils.notebook.exit(json.dumps(resumo, ensure_ascii=False))
