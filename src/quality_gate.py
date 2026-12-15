"""Quality gate: diz se o modelo escolhido no treino pode ser registrado e ir para o endpoint.

Os limites estão em config.CRITERIOS e foram definidos antes do treino. Eles são medidos nos pares de
teste, que nenhuma etapa anterior usou. As justificativas estão em docs/problema.md, e o resultado, em
docs/quality_gate.md.
"""

from __future__ import annotations

import operator
from datetime import datetime

import numpy as np
import pandas as pd

from . import analise, avaliacao, config, metricas

APROVADO, REPROVADO = "aprovado", "reprovado"
EXIGENCIAS = {"maior que": operator.gt, "pelo menos": operator.ge, "igual a": operator.eq}
GENEROS = {"F": "meninas", "M": "meninos"}
CRITERIOS = [
    "pr_auc_acima_da_regra_simples", "recall_na_lista", "recall_na_lista_meninas", "recall_na_lista_meninos",
    "ganho_de_brier", "falhas_no_contrato",
]

COLUNAS = [
    ("id_execucao", "STRING", "Execução do job que fez a medida"),
    ("medido_em", "TIMESTAMP", "Data e hora da medida, em UTC"),
    ("run_modelo", "STRING", "Run do MLflow em que o modelo foi gravado"),
    ("impressao_digital", "STRING", "Código do que o modelo prevê para os pares de treino. Modelos iguais têm o mesmo código"),
    ("ano_teste", "INT", "Ano de origem dos pares de teste"),
    ("criterio", "STRING", "Nome do critério"),
    ("valor", "DOUBLE", "Valor medido no teste"),
    ("exigencia", "STRING", "Como o valor é comparado com o limite: maior que, pelo menos ou igual a"),
    ("limite", "DOUBLE", "Limite definido antes do treino, em src/config.py"),
    ("passou", "BOOLEAN", "Se o valor atende ao limite"),
    ("detalhe", "STRING", "Contas por trás do valor"),
]


def _texto(valor: float) -> str:
    return f"{valor:.3f}".replace(".", ",").replace("-", "−")


def _ganho(alvo, risco, regra, pesos: np.ndarray) -> tuple[float, float, float]:
    """Ganho de PR-AUC sobre a regra simples e o intervalo de 95% dele, com os mesmos sorteios de alunos nos dois."""
    do_modelo, da_regra = (metricas.desempenho_da_ordenacao(alvo, r)["pr_auc"] for r in (risco, regra))
    sorteadas = np.subtract(*(metricas.pr_auc_com_pesos(alvo, r, pesos) for r in (risco, regra)))
    return do_modelo - da_regra, *avaliacao.intervalo(sorteadas[~np.isnan(sorteadas)])


def medir(pares: pd.DataFrame, risco, taxa_do_treino: float, contrato: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por critério, com o valor no teste, o limite e se passou.

    `taxa_do_treino` é a parte dos alunos que chegou a Quartzo nos pares de treino. `contrato` é a tabela
    de contrato.conferir, com um caso por linha.
    """
    if pares["ano"].nunique() != 1:
        raise ValueError("O teste precisa ter um ano de origem só, porque a lista é montada por ano.")
    alvo, risco = pares["alvo"].to_numpy(dtype=int), np.asarray(risco, dtype=float)
    regra = metricas.risco_da_regra_simples(pares)
    do_modelo, da_regra = (metricas.desempenho_da_ordenacao(alvo, r) for r in (risco, regra))
    ganho, ganho_de, ganho_ate = _ganho(alvo, risco, regra, avaliacao.sortear_alunos(pares))
    brier, brier_da_taxa = metricas.brier(alvo, risco), metricas.brier(alvo, np.full(len(alvo), taxa_do_treino))
    na_lista, caso = metricas.na_lista(risco), alvo == 1
    limites = config.CRITERIOS

    linhas = [
        ("pr_auc_acima_da_regra_simples", ganho, "maior que", limites["pr_auc_acima_da_regra_simples"],
         f"PR-AUC de {_texto(do_modelo['pr_auc'])} no modelo e de {_texto(da_regra['pr_auc'])} na regra simples, "
         f"com ganho de {_texto(ganho_de)} a {_texto(ganho_ate)} no intervalo de 95%"),
        ("recall_na_lista", do_modelo["recall_na_lista"], "pelo menos", limites["recall_minimo_na_lista"],
         f"{(na_lista & caso).sum()} dos {caso.sum()} casos estão na lista de {na_lista.sum()} alunos"),
    ]
    for sigla, nome in GENEROS.items():
        do_grupo = caso & (pares["genero"].to_numpy() == sigla)
        pegos = (na_lista & do_grupo).sum()
        linhas.append((
            f"recall_na_lista_{nome}", pegos / do_grupo.sum() if do_grupo.any() else np.nan, "pelo menos",
            limites["recall_minimo_na_lista_por_genero"], f"{pegos} dos {do_grupo.sum()} casos entre {nome} estão na lista",
        ))
    falhas = int((~contrato["passou"]).sum())
    linhas += [
        ("ganho_de_brier", brier_da_taxa - brier, "maior que", limites["ganho_minimo_de_brier"],
         f"Brier de {_texto(brier)} no modelo e de {_texto(brier_da_taxa)} com a mesma chance para todos"),
        ("falhas_no_contrato", float(falhas), "igual a", 0.0, f"{len(contrato) - falhas} dos {len(contrato)} casos do contrato tiveram a resposta esperada"),
    ]
    tabela = pd.DataFrame(linhas, columns=["criterio", "valor", "exigencia", "limite", "detalhe"]).astype({"valor": float, "limite": float})
    passou = [bool(EXIGENCIAS[e](v, l)) for e, v, l in zip(tabela["exigencia"], tabela["valor"], tabela["limite"])]
    tabela.insert(4, "passou", passou)
    return tabela


def decidir(criterios: pd.DataFrame) -> str:
    """Aprovado só quando todos os critérios foram medidos e passaram."""
    completo = sorted(criterios["criterio"]) == sorted(CRITERIOS)
    return APROVADO if completo and criterios["passou"].all() else REPROVADO


def registros(criterios: pd.DataFrame, id_execucao: str, medido_em: datetime, run_modelo: str, digital: str, ano: int = config.ANO_TESTE) -> pd.DataFrame:
    """Os critérios com a identificação da medida, no formato da tabela quality_gate."""
    medida = {"id_execucao": id_execucao, "medido_em": medido_em, "run_modelo": run_modelo, "impressao_digital": digital, "ano_teste": ano}
    return criterios.assign(**medida)[[nome for nome, _, _ in COLUNAS]]


def conferir_uso_do_teste(historico: pd.DataFrame, digital: str, ano: int = config.ANO_TESTE) -> None:
    """Para se outro modelo já foi medido neste teste.

    Medir um segundo modelo depois de ver o resultado do primeiro seria escolher o modelo pelo teste, e o
    resultado deixaria de valer como prova. Medir o mesmo modelo de novo não tem esse problema.
    """
    outros = historico[(historico["ano_teste"] == ano) & (historico["impressao_digital"] != digital)]
    if not outros.empty:
        raise RuntimeError(
            f"O teste com os pares que saem de {ano} já foi usado com outro modelo (run {outros['run_modelo'].iloc[0]}). "
            "Um modelo novo precisa de um teste novo, com os pares do ano seguinte."
        )


def comparar_com_a_regra(pares: pd.DataFrame, risco, alunos_do_treino) -> pd.DataFrame:
    """Modelo e regra simples no teste todo, em quem já estava no treino e em quem o modelo nunca viu.

    Não decide nada. Mostra a margem de erro do ganho e se o resultado depende de alunos conhecidos. A
    lista é uma só, com todos os alunos.
    """
    alvo, risco, regra = pares["alvo"].to_numpy(dtype=int), np.asarray(risco, dtype=float), metricas.risco_da_regra_simples(pares)
    lista, lista_da_regra = metricas.na_lista(risco), metricas.na_lista(regra)
    conhecido = pares["id_aluno"].isin(set(alunos_do_treino)).to_numpy()
    pesos = avaliacao.sortear_alunos(pares)
    linhas = []
    for grupo, parte in (("Todos", np.ones(len(pares), dtype=bool)), ("Já estavam no treino", conhecido), ("Novos para o modelo", ~conhecido)):
        if not alvo[parte].any():  # sem nenhum caso não há o que medir no grupo
            continue
        do_modelo, da_regra = (metricas.desempenho_da_ordenacao(alvo[parte], r[parte]) for r in (risco, regra))
        ganho, ganho_de, ganho_ate = _ganho(alvo[parte], risco[parte], regra[parte], pesos[:, parte])
        casos, pegos = int(alvo[parte].sum()), int((lista & (alvo == 1))[parte].sum())
        recall_de, recall_ate = analise.intervalo_wilson(pegos, casos)
        linhas.append({
            "grupo": grupo, "alunos": int(parte.sum()), "casos": casos, "previsto": risco[parte].mean(), "observado": alvo[parte].mean(),
            "pr_auc": do_modelo["pr_auc"], "pr_auc_da_regra": da_regra["pr_auc"],
            "ganho": ganho, "ganho_de": ganho_de, "ganho_ate": ganho_ate,
            "casos_na_lista": pegos, "recall": pegos / casos, "recall_de": recall_de, "recall_ate": recall_ate,
            "recall_da_regra": int((lista_da_regra & (alvo == 1))[parte].sum()) / casos,
            "precisao": metricas.desempenho_da_selecao(alvo[parte], lista[parte])["precisao"],
            "precisao_da_regra": metricas.desempenho_da_selecao(alvo[parte], lista_da_regra[parte])["precisao"],
        })
    return pd.DataFrame(linhas)


def comparar_listas(pares: pd.DataFrame, risco) -> pd.DataFrame:
    """Quem entra nas duas listas e quem entra em uma só, com a parte de cada grupo que chegou a Quartzo.

    Mostra o que mudaria para a equipe se ela trocasse a regra simples pelo modelo.
    """
    do_modelo, da_regra = metricas.na_lista(risco), metricas.na_lista(metricas.risco_da_regra_simples(pares))
    nomes = ["Nas duas listas", "Só na lista do modelo", "Só na lista da regra simples", "Em nenhuma"]
    lista = pd.Categorical(np.select([do_modelo & da_regra, do_modelo, da_regra], nomes[:3], nomes[3]), nomes, ordered=True)
    dados = pd.DataFrame({"lista": lista, "alvo": pares["alvo"].to_numpy(dtype=int)})
    return dados.groupby("lista", observed=True)["alvo"].agg(alunos="size", casos="sum", observado="mean").reset_index()
