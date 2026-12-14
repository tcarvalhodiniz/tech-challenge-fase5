"""Divisões usadas para escolher o modelo. Os pares de teste não entram em nenhuma delas."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from . import config

PARTES = 5


def _conferir_treino(pares: pd.DataFrame) -> None:
    if not pares["ano"].isin(config.ANOS_TREINO).all():
        raise ValueError("A escolha do modelo usa só os pares de treino, e a tabela tem pares de outro ano.")


def temporal(pares: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Treina nos pares que saem de 2022 e valida nos que saem de 2023, na mesma ordem do uso real."""
    _conferir_treino(pares)
    primeiro, ultimo = config.ANOS_TREINO
    return np.flatnonzero(pares["ano"] == primeiro), np.flatnonzero(pares["ano"] == ultimo)


def por_aluno(pares: pd.DataFrame, partes: int = PARTES, semente: int = config.SEMENTE) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Validação cruzada em que um aluno nunca está no treino e na validação da mesma parte.

    O mesmo aluno pode ter um par que sai de 2022 e outro que sai de 2023. Numa divisão ao acaso, o
    modelo seria avaliado em alunos que já viu.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    _conferir_treino(pares)
    divisor = StratifiedGroupKFold(n_splits=partes, shuffle=True, random_state=semente)
    yield from divisor.split(pares, pares["alvo"].astype(int), pares["id_aluno"])
