"""Métricas de ordenação por risco, usadas na análise, no treino e no quality gate."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config


def na_lista(risco, fracao: float = config.FRACAO_LISTA) -> np.ndarray:
    """Marca os alunos de maior risco que entram na lista de acompanhamento."""
    risco = np.asarray(risco, dtype=float)
    vagas = math.ceil(len(risco) * fracao)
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


def risco_da_regra_simples(pares: pd.DataFrame) -> np.ndarray:
    """Referência sem modelo: quanto menor o INDE do ano, maior o risco."""
    return -pares["inde"].to_numpy(dtype=float)
