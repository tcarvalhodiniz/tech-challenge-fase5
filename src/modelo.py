"""O modelo como vai para o MLflow e para o endpoint: contrato, features, estimador e explicação.

Os arquivos de src/ vão junto com o modelo registrado, então o endpoint roda o mesmo código do treino.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.base import BaseEstimator, ClassifierMixin

from . import config, features

# Aluno de comparação da explicação: na média do ano nos três indicadores e com 1 ano de atraso, que é a
# mediana dos alunos de 2023 a 2025
ALUNO_TIPICO = {"ida": 0.0, "ieg": 0.0, "ipv": 0.0, "anos_atraso": 1.0}

SAIDAS = [
    ("probabilidade", "DOUBLE", "Chance de o aluno estar em Quartzo no ano seguinte, se continuar no programa"),
    ("faixa", "STRING", "Risco alto, médio ou baixo, pelos cortes de config.FAIXAS"),
    ("contribuicao_ida", "DOUBLE", "Quanto da chance vem do IDA: a chance menos a que ele teria com o IDA na média do ano"),
    ("contribuicao_ieg", "DOUBLE", "O mesmo para o IEG"),
    ("contribuicao_ipv", "DOUBLE", "O mesmo para o IPV"),
    ("contribuicao_anos_atraso", "DOUBLE", "O mesmo para o atraso, na comparação com 1 ano de atraso"),
]

LINHAS_NO_AVISO = 10


class EntradaInvalida(ValueError):
    """A entrada não segue o contrato. A mensagem diz o que corrigir em cada linha."""


def conferir(entradas: pd.DataFrame) -> None:
    """Para se alguma linha estiver fora do contrato de features.CONTRATO."""
    if entradas.empty:
        raise EntradaInvalida("A entrada não tem nenhum aluno")
    try:
        achados = features.problemas(entradas)
    except ValueError as erro:
        raise EntradaInvalida(str(erro)) from erro
    avisos = [f"linha {i}: {texto}" for i, texto in enumerate(achados, start=1) if texto]
    if avisos:
        resto = len(avisos) - LINHAS_NO_AVISO
        final = f" | e mais {resto} linhas com problema" if resto > 0 else ""
        raise EntradaInvalida(" | ".join(avisos[:LINHAS_NO_AVISO]) + final)


def faixa_de_risco(risco) -> np.ndarray:
    risco = np.asarray(risco, dtype=float)
    return np.select([risco >= config.FAIXAS["alto"], risco >= config.FAIXAS["médio"]], ["alto", "médio"], "baixo")


def impressao_digital(previsoes: pd.DataFrame) -> str:
    """Código curto das chances previstas para um conjunto fixo de alunos. Modelos iguais têm o mesmo código.

    Serve para conferir que o modelo treinado, o medido no teste e o registrado são o mesmo.
    """
    chances = previsoes["probabilidade"].to_numpy(dtype="float64").round(6)
    return hashlib.sha256(chances.tobytes()).hexdigest()[:12]


class RiscoDeQuartzo:
    """Recebe os seis campos do contrato e devolve as colunas de SAIDAS, uma linha por aluno."""

    def __init__(self, estimador, medias: pd.DataFrame):
        self.estimador = estimador
        self.medias = medias

    def _risco(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimador.predict_proba(X)[:, 1]

    def prever(self, entradas: pd.DataFrame) -> pd.DataFrame:
        conferir(entradas)
        X = features.para_o_modelo(entradas, self.medias)
        risco = self._risco(X)
        saida = pd.DataFrame({"probabilidade": risco, "faixa": faixa_de_risco(risco)}, index=entradas.index)
        for nome, valor in ALUNO_TIPICO.items():
            saida[f"contribuicao_{nome}"] = risco - self._risco(X.assign(**{nome: valor}))
        return saida[[nome for nome, _, _ in SAIDAS]]


class RiscoPeloINDE(ClassifierMixin, BaseEstimator):
    """Prevê o INDE do ano seguinte e transforma a previsão na chance de ele ficar abaixo de 6.

    Aprende com o INDE de todos os alunos, e não só com quem chegou a Quartzo. A chance sai da
    distribuição normal dos erros da regressão.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, inde_do_ano_seguinte):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        resposta = np.asarray(inde_do_ano_seguinte, dtype=float)
        self.regressao_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(X, resposta)
        erro = resposta - self.regressao_.predict(X)
        self.desvio_ = float(erro.std(ddof=np.shape(X)[1] + 1))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        chance = ndtr((config.CORTE_QUARTZO - self.regressao_.predict(X)) / self.desvio_)
        return np.column_stack([1 - chance, chance])
