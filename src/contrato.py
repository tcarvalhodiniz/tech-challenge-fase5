"""Teste do contrato: o que o modelo precisa responder e o que precisa recusar, com o motivo.

O teste recebe a função que faz a previsão. Assim ele serve para o modelo gravado no MLflow, para a versão
do Unity Catalog e para o endpoint.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pandas as pd

from . import config, features, modelo


def exemplo() -> pd.DataFrame:
    """Dois alunos inventados, o primeiro com risco baixo e o segundo com risco alto."""
    alunos = [
        {"ano": 2025, "idade": 12, "fase": 5, "ida": 7.5, "ieg": 9.0, "ipv": 8.0},
        {"ano": 2025, "idade": 14, "fase": 4, "ida": 4.0, "ieg": 7.0, "ipv": 6.0},
    ]
    return pd.DataFrame(alunos)[features.ENTRADAS].astype("float64")


def entradas_erradas() -> dict[str, tuple[pd.DataFrame, str]]:
    """Um erro por caso, nos alunos inventados, com a expressão que a resposta precisa conter.

    É o que a pessoa lê para saber o que corrigir.
    """
    certa, primeiro, ultimo = exemplo(), config.ANOS[0], config.ANOS[-1]
    return {
        "IDA fora da escala": (certa.assign(ida=65.0), "ida precisa ir de 0 a 10"),
        "IPV vazio": (certa.assign(ipv=np.nan), "ipv está vazio"),
        "Ano sem média": (certa.assign(ano=ultimo + 1.0), f"ano precisa ir de {primeiro} a {ultimo}"),
        "Idade que não combina com a fase": (certa.assign(idade=25.0), "idade e fase não combinam"),
        # O MLflow confere as colunas antes do modelo e tem a mensagem dele, em inglês
        "Campo que falta": (certa.drop(columns="idade"), r"(missing inputs|Faltam campos na entrada).*idade"),
    }


def _resposta_certa(entradas: pd.DataFrame, saida: pd.DataFrame) -> bool:
    """Uma linha por aluno, sem vazio, com a chance de 0 a 1 e a faixa que corresponde a ela."""
    return bool(
        list(saida.columns) == [nome for nome, _, _ in modelo.SAIDAS]
        and len(saida) == len(entradas)
        and saida.notna().all(axis=None)
        and saida["probabilidade"].between(0, 1).all()
        and (saida["faixa"].to_numpy() == modelo.faixa_de_risco(saida["probabilidade"])).all()
    )


def _motivo(erro: Exception) -> str:
    """A parte da mensagem que diz o que corrigir. O MLflow repete os dados e todas as colunas antes dela."""
    return str(erro).split("Error: ")[-1]


def conferir(prever: Callable[[pd.DataFrame], pd.DataFrame], entradas: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por caso, com o que era esperado, o que veio e se passou.

    `entradas` são linhas corretas. Os casos com erro usam os dois alunos inventados.
    """
    certa = _resposta_certa(entradas, prever(entradas))
    linhas = [{
        "caso": f"{len(entradas)} entradas corretas", "esperado": "uma resposta por aluno, com chance de 0 a 1",
        "resposta": "como esperado" if certa else "fora do esperado", "passou": certa,
    }]
    for caso, (entrada, motivo) in entradas_erradas().items():
        try:
            prever(entrada)
            resposta = "aceitou a entrada"
        except Exception as erro:  # cada forma de chamar o modelo tem um tipo de erro
            resposta = _motivo(erro)
        linhas.append({"caso": caso, "esperado": "recusa com o motivo", "resposta": resposta[:200], "passou": bool(re.search(motivo, resposta))})
    return pd.DataFrame(linhas)
