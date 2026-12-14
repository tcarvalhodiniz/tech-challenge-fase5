"""Avaliação de um modelo nas duas validações. Os pares de teste não entram em nenhuma delas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, metricas, validacao

# A divisão por aluno é refeita com outros sorteios, e o resultado é a média deles
REPETICOES = 5
# Quantas vezes os alunos são sorteados de novo para medir a margem de erro
REAMOSTRAS = 1000


@dataclass(frozen=True)
class Previsoes:
    """Risco que cada par recebeu quando estava fora do treino."""

    por_aluno: np.ndarray  # uma linha por sorteio da divisão, uma coluna por par
    ano_seguinte: np.ndarray  # só os pares do último ano de treino; os outros ficam vazios
    probabilidade: bool = True  # a regra simples ordena os alunos, mas não dá uma probabilidade


def prever(
    criar_modelo: Callable, X: pd.DataFrame, pares: pd.DataFrame, repeticoes: int = REPETICOES, aprende: str = "alvo",
) -> Previsoes:
    """Treina e prevê em cada divisão das duas validações.

    `criar_modelo` devolve um modelo novo a cada chamada. Tudo que ele aprende, inclusive preenchimento
    e escala, sai só da parte de treino de cada divisão. `aprende` é a coluna dos pares usada como
    resposta no treino; a avaliação é sempre com o alvo.
    """
    X, pares = X.reset_index(drop=True), pares.reset_index(drop=True)
    resposta = pares[aprende].to_numpy()

    def risco(treino, parte) -> np.ndarray:
        return criar_modelo().fit(X.iloc[treino], resposta[treino]).predict_proba(X.iloc[parte])[:, 1]

    por_aluno = np.empty((repeticoes, len(pares)))
    for repeticao in range(repeticoes):
        for treino, parte in validacao.por_aluno(pares, semente=config.SEMENTE + repeticao):
            por_aluno[repeticao, parte] = risco(treino, parte)
    ano_seguinte = np.full(len(pares), np.nan)
    treino, parte = validacao.temporal(pares)
    ano_seguinte[parte] = risco(treino, parte)
    return Previsoes(por_aluno, ano_seguinte)


def prever_com_a_regra_simples(pares: pd.DataFrame) -> Previsoes:
    """A lista ordenada pelo INDE do ano, sem modelo, no mesmo formato."""
    risco = metricas.risco_da_regra_simples(pares)
    _, parte = validacao.temporal(pares)
    ano_seguinte = np.full(len(pares), np.nan)
    ano_seguinte[parte] = risco[parte]
    return Previsoes(risco[np.newaxis, :], ano_seguinte, probabilidade=False)


def medir(previsoes: Previsoes, pares: pd.DataFrame) -> dict[str, float]:
    """Desempenho nas duas validações.

    Quando o risco é uma probabilidade, entram também o Brier e o risco médio previsto para o ano
    seguinte, que deveria ficar perto da taxa de Quartzo observada.
    """
    alvo = pares["alvo"].to_numpy(dtype=int)
    parte = ~np.isnan(previsoes.ano_seguinte)
    por_aluno = pd.DataFrame([metricas.desempenho_dentro_do_ano(alvo, risco, pares["ano"]) for risco in previsoes.por_aluno]).mean()
    ano_seguinte = metricas.desempenho_da_ordenacao(alvo[parte], previsoes.ano_seguinte[parte])
    medidas = {}
    for medida, nome in (("pr_auc", "pr_auc"), ("roc_auc", "roc_auc"), ("recall_na_lista", "recall"), ("precisao_na_lista", "precisao")):
        medidas[f"{nome}_por_aluno"] = float(por_aluno[medida])
        medidas[f"{nome}_ano_seguinte"] = float(ano_seguinte[medida])
    if previsoes.probabilidade:
        medidas["brier_por_aluno"] = float(np.mean([metricas.brier(alvo, risco) for risco in previsoes.por_aluno]))
        medidas["brier_ano_seguinte"] = metricas.brier(alvo[parte], previsoes.ano_seguinte[parte])
        medidas["risco_medio_ano_seguinte"] = float(previsoes.ano_seguinte[parte].mean())
    return medidas


def sortear_alunos(pares: pd.DataFrame, reamostras: int = REAMOSTRAS) -> np.ndarray:
    """Quantas vezes cada par aparece em cada reamostra. Os pares do mesmo aluno entram e saem juntos."""
    aluno, unicos = pd.factorize(pares["id_aluno"])
    chance = np.full(len(unicos), 1 / len(unicos))
    sorteio = np.random.default_rng(config.SEMENTE).multinomial(len(unicos), chance, size=reamostras)
    return sorteio[:, aluno].astype(float)


def intervalo(valores) -> tuple[float, float]:
    """Faixa em que uma medida cai em 95% das reamostras."""
    de, ate = np.percentile(valores, [2.5, 97.5])
    return float(de), float(ate)


def pr_auc_nas_reamostras(previsoes: Previsoes, pares: pd.DataFrame, pesos: np.ndarray) -> dict[str, np.ndarray]:
    """A PR-AUC das duas validações em cada reamostra. A margem de erro é a variação entre elas."""
    alvo, ano = pares["alvo"].to_numpy(dtype=int), pares["ano"].to_numpy(dtype=int)
    por_aluno = [
        metricas.pr_auc_com_pesos(alvo[ano == a], risco[ano == a], pesos[:, ano == a])
        for risco in previsoes.por_aluno for a in np.unique(ano)
    ]
    parte = ~np.isnan(previsoes.ano_seguinte)
    return {
        "pr_auc_por_aluno": np.mean(por_aluno, axis=0),
        "pr_auc_ano_seguinte": metricas.pr_auc_com_pesos(alvo[parte], previsoes.ano_seguinte[parte], pesos[:, parte]),
    }
