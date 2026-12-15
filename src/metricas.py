"""Métricas de ordenação por risco, usadas na análise, no treino e no quality gate."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config


def na_lista(risco, fracao: float = config.FRACAO_LISTA) -> np.ndarray:
    """Marca os alunos de maior risco que entram na lista de acompanhamento."""
    risco = np.asarray(risco, dtype=float)
    # O round evita uma vaga a mais quando a conta dá 7,000000000000001, como em 20% de 35
    vagas = math.ceil(round(len(risco) * fracao, 6))
    marcados = np.zeros(len(risco), dtype=bool)
    marcados[np.argsort(-risco, kind="stable")[:vagas]] = True
    return marcados


def desempenho_da_selecao(alvo, selecionados) -> dict:
    """Recall e precisão de um grupo de alunos escolhido para acompanhamento."""
    alvo = np.asarray(alvo, dtype=int)
    selecionados = np.asarray(selecionados, dtype=bool)
    acertos = int(alvo[selecionados].sum())
    return {
        "selecionados": int(selecionados.sum()),
        "acertos": acertos,
        "recall": float(acertos / alvo.sum()) if alvo.sum() else float("nan"),
        "precisao": float(acertos / selecionados.sum()) if selecionados.sum() else float("nan"),
    }


def desempenho_da_ordenacao(alvo, risco, fracao: float = config.FRACAO_LISTA) -> dict:
    """PR-AUC, ROC-AUC e o desempenho da lista formada pela fração de maior risco."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    alvo = np.asarray(alvo, dtype=int)
    risco = np.asarray(risco, dtype=float)
    lista = desempenho_da_selecao(alvo, na_lista(risco, fracao))
    return {
        "alunos": len(alvo),
        "taxa": float(alvo.mean()),
        "pr_auc": float(average_precision_score(alvo, risco)),
        "roc_auc": float(roc_auc_score(alvo, risco)),
        "alunos_na_lista": lista["selecionados"],
        "recall_na_lista": lista["recall"],
        "precisao_na_lista": lista["precisao"],
    }


def desempenho_dentro_do_ano(alvo, risco, ano) -> dict:
    """Média do desempenho de cada ano de origem, com uma lista por ano, como no uso real.

    Com os anos misturados, um modelo ganharia pontos só por reconhecer o ano de cada aluno.
    """
    alvo, risco, ano = np.asarray(alvo, dtype=int), np.asarray(risco, dtype=float), np.asarray(ano, dtype=int)
    por_ano = [desempenho_da_ordenacao(alvo[ano == a], risco[ano == a]) for a in np.unique(ano)]
    return {nome: float(np.mean([d[nome] for d in por_ano])) for nome in ("pr_auc", "roc_auc", "recall_na_lista", "precisao_na_lista")}


def brier(alvo, risco) -> float:
    """Erro quadrático médio da probabilidade: zero é perfeito, e quanto menor, melhor."""
    return float(np.mean((np.asarray(risco, dtype=float) - np.asarray(alvo, dtype=float)) ** 2))


def pr_auc_com_pesos(alvo, risco, pesos: np.ndarray) -> np.ndarray:
    """PR-AUC para várias amostras de uma vez. Cada linha de `pesos` diz quantas vezes cada aluno conta.

    É a mesma conta da average_precision_score do scikit-learn, feita em bloco para ser rápida. Uma amostra
    sem nenhum caso não tem PR-AUC e fica vazia.
    """
    alvo, risco = np.asarray(alvo, dtype=float), np.asarray(risco, dtype=float)
    ordem = np.argsort(-risco, kind="stable")
    # Riscos iguais entram juntos na lista, então a precisão é medida no fim de cada empate
    fim_do_empate = np.r_[np.flatnonzero(np.diff(risco[ordem])), len(risco) - 1]
    total = np.cumsum(pesos[:, ordem], axis=1)[:, fim_do_empate]
    casos = np.cumsum(pesos[:, ordem] * alvo[ordem], axis=1)[:, fim_do_empate]
    precisao = np.divide(casos, total, out=np.zeros_like(casos), where=total > 0)
    area = (np.diff(casos, axis=1, prepend=0) * precisao).sum(axis=1)
    return np.divide(area, casos[:, -1], out=np.full(len(casos), np.nan), where=casos[:, -1] > 0)


def risco_da_regra_simples(pares: pd.DataFrame) -> np.ndarray:
    """Referência sem modelo: quanto menor o INDE do ano, maior o risco."""
    return -pares["inde"].to_numpy(dtype=float)
