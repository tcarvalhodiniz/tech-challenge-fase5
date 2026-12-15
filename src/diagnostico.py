"""Como o modelo escolhido acerta e erra: tamanho da lista, calibração, grupos e casos que ficam de fora.

Usa só previsões feitas para alunos que estavam fora do treino, com uma lista por ano de origem, como no
uso real.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from . import analise, avaliacao, config, metricas
from .modelo import faixa_de_risco

TAMANHOS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
GRUPOS = ["Gênero", "Escola", "Fase", "Pedra do ano", "Ano"]

# Como ler o peso de cada feature: a mudança que aumenta o risco e o sinal dela
MUDANCAS = {
    "ida": ("1 ponto a menos no IDA", -1), "ieg": ("1 ponto a menos no IEG", -1),
    "ipv": ("1 ponto a menos no IPV", -1), "anos_atraso": ("1 ano a mais de atraso", 1),
}


def risco_fora_do_treino(previsoes: avaliacao.Previsoes) -> np.ndarray:
    """Um risco por par: a média dos sorteios da validação por aluno."""
    return previsoes.por_aluno.mean(axis=0)


def lista(pares: pd.DataFrame, risco, fracao: float = config.FRACAO_LISTA) -> np.ndarray:
    """Marca quem entra na lista, montada separadamente em cada ano de origem."""
    risco, ano = np.asarray(risco, dtype=float), pares["ano"].to_numpy(dtype=int)
    marcados = np.zeros(len(pares), dtype=bool)
    for a in np.unique(ano):
        marcados[ano == a] = metricas.na_lista(risco[ano == a], fracao)
    return marcados


def tamanhos_da_lista(pares: pd.DataFrame, risco, fracoes=TAMANHOS) -> pd.DataFrame:
    """O que muda com o tamanho da lista: casos que ela pega, casos que ficam fora e conversas a mais."""
    alvo, regra = pares["alvo"].to_numpy(dtype=int), metricas.risco_da_regra_simples(pares)
    linhas = []
    for fracao in fracoes:
        do_modelo = metricas.desempenho_da_selecao(alvo, lista(pares, risco, fracao))
        da_regra = metricas.desempenho_da_selecao(alvo, lista(pares, regra, fracao))
        linhas.append({
            "tamanho": fracao, "alunos": do_modelo["selecionados"], "casos_na_lista": do_modelo["acertos"],
            "casos_fora": int(alvo.sum()) - do_modelo["acertos"], "conversas_a_mais": do_modelo["selecionados"] - do_modelo["acertos"],
            "recall": do_modelo["recall"], "precisao": do_modelo["precisao"],
            "recall_da_regra": da_regra["recall"], "precisao_da_regra": da_regra["precisao"],
        })
    return pd.DataFrame(linhas)


def _taxas(dados: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Alunos, casos, risco médio previsto e taxa observada, com intervalo, em cada valor da coluna."""
    tabela = analise.taxa_por_grupo(dados, coluna)
    tabela.insert(3, "previsto", dados.groupby(coluna, observed=True)["risco"].mean().to_numpy())
    return tabela.rename(columns={"taxa": "observado", "ic_inferior": "observado_de", "ic_superior": "observado_ate"})


def calibracao(pares: pd.DataFrame, risco) -> pd.DataFrame:
    """Risco previsto e taxa observada em grupos de alunos ordenados do menor para o maior risco."""
    risco = np.asarray(risco, dtype=float)
    nomes = ["20% de menor risco", "20% a 40%", "40% a 60%", "60% a 80%", "80% a 90%", "10% de maior risco"]
    grupo = pd.qcut(pd.Series(risco).rank(method="first"), [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1], labels=nomes)
    return _taxas(pd.DataFrame({"grupo": grupo, "risco": risco, "alvo": pares["alvo"].to_numpy(dtype=int)}), "grupo")


def por_faixa(pares: pd.DataFrame, risco) -> pd.DataFrame:
    """Quantos alunos de cada faixa de risco chegaram a Quartzo."""
    faixa = pd.Categorical(faixa_de_risco(risco), ["baixo", "médio", "alto"], ordered=True)
    return _taxas(pd.DataFrame({"faixa": faixa, "risco": np.asarray(risco, dtype=float), "alvo": pares["alvo"].to_numpy(dtype=int)}), "faixa")


def por_grupo(pares: pd.DataFrame, risco, fracao: float = config.FRACAO_LISTA) -> pd.DataFrame:
    """Calibração e recall na lista em cada grupo de alunos. A lista é uma só por ano, com todos juntos."""
    dados = analise.com_grupos(pares).assign(risco=np.asarray(risco, dtype=float))
    dados["pego"] = lista(pares, risco, fracao) & (dados["alvo"] == 1)
    dados["Pedra do ano"] = pd.Categorical(dados["pedra"], analise.PEDRAS, ordered=True)
    dados["Ano"] = dados["ano"].astype(int).astype(str)
    partes = []
    for grupo in GRUPOS:
        tabela = _taxas(dados, grupo).rename(columns={grupo: "valor"})
        tabela["casos_na_lista"] = dados.groupby(grupo, observed=True)["pego"].sum().to_numpy()
        tabela["recall"] = tabela["casos_na_lista"] / tabela["casos"]
        limites = [analise.intervalo_wilson(c, n) for c, n in zip(tabela["casos_na_lista"], tabela["casos"])]
        tabela["recall_de"], tabela["recall_ate"] = zip(*limites)
        tabela.insert(0, "grupo", grupo)
        partes.append(tabela.astype({"valor": str}))
    return pd.concat(partes, ignore_index=True)


def listas_por_genero(pares: pd.DataFrame, risco, fracao: float = config.FRACAO_LISTA) -> pd.DataFrame:
    """Recall de meninas e de meninos com uma lista só, com uma lista para cada grupo e com a regra simples.

    Com uma lista só, entra mais gente do grupo que tem risco maior em média. Com uma lista para cada grupo,
    os dois têm a mesma parte dos alunos na lista.
    """
    risco, caso = np.asarray(risco, dtype=float), pares["alvo"].to_numpy(dtype=int) == 1
    genero = analise.com_grupos(pares)["Gênero"].to_numpy()
    unica, da_regra = lista(pares, risco, fracao), lista(pares, metricas.risco_da_regra_simples(pares), fracao)
    separada, grupos = np.zeros(len(pares), dtype=bool), {"Todos": np.ones(len(pares), dtype=bool)}
    for nome in ("Meninas", "Meninos"):
        grupos[nome] = genero == nome
        separada[grupos[nome]] = lista(pares[grupos[nome]], risco[grupos[nome]], fracao)
    return pd.DataFrame([{
        "grupo": nome, "alunos": int(parte.sum()), "casos": int((parte & caso).sum()), "parte_na_lista_unica": unica[parte].mean(),
        "recall_lista_unica": unica[parte & caso].mean(), "recall_lista_por_grupo": separada[parte & caso].mean(), "recall_da_regra": da_regra[parte & caso].mean(),
    } for nome, parte in grupos.items()])


def perfil_dos_erros(pares: pd.DataFrame, risco, fracao: float = config.FRACAO_LISTA) -> pd.DataFrame:
    """Média dos indicadores de quem a lista pegou, de quem ela deixou passar e de quem entrou sem precisar."""
    na_lista, caso = lista(pares, risco, fracao), pares["alvo"].to_numpy(dtype=int) == 1
    nomes = ["Caso na lista", "Caso fora da lista", "Na lista, sem chegar a Quartzo", "Fora da lista, sem chegar a Quartzo"]
    situacao = pd.Categorical(np.select([na_lista & caso, ~na_lista & caso, na_lista & ~caso], nomes[:3], nomes[3]), nomes, ordered=True)
    colunas = ["inde", "ida", "ieg", "ipv", "anos_atraso", "inde_destino"]
    dados = pares[colunas].astype("float64").assign(risco=np.asarray(risco, dtype=float), situacao=situacao)
    medias = dados.groupby("situacao", observed=True).mean()
    medias.insert(0, "alunos", dados.groupby("situacao", observed=True).size())
    return medias.reset_index()


def pesos_das_features(criar_modelo: Callable, X: pd.DataFrame, pares: pd.DataFrame, reamostras: int = avaliacao.REAMOSTRAS) -> pd.DataFrame:
    """Razão de chances de cada feature em um modelo linear, com intervalo de 95% por reamostra de alunos.

    Uma razão de 2 quer dizer que a mudança dobra a chance, com as outras features iguais.
    """
    alvo = pares["alvo"].to_numpy(dtype=int)

    def razoes(linhas) -> np.ndarray:
        escala, regressao = criar_modelo().fit(X.iloc[linhas], alvo[linhas])
        por_unidade = regressao.coef_[0] / escala.scale_
        return np.exp([MUDANCAS[nome][1] * peso for nome, peso in zip(X.columns, por_unidade)])

    vezes = avaliacao.sortear_alunos(pares, reamostras).astype(int)
    sorteadas = np.array([razoes(np.repeat(np.arange(len(pares)), v)) for v in vezes])
    tabela = pd.DataFrame({"feature": X.columns, "mudanca": [MUDANCAS[n][0] for n in X.columns], "razao_de_chances": razoes(np.arange(len(pares)))})
    tabela["de"], tabela["ate"] = np.percentile(sorteadas, [2.5, 97.5], axis=0)
    return tabela
