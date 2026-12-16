"""Chamada ao endpoint do modelo, com as mensagens de erro em português.

As funções recebem `chamar`, a função do SDK da Databricks que faz a chamada à API
(`WorkspaceClient().api_client.do`). No Databricks Apps, o SDK usa a identidade do próprio app, que só tem
permissão para consultar o endpoint. Nenhum token aparece no código.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pandas as pd

from leitura import SAIDAS

Chamar = Callable[..., dict]


class ErroDoModelo(Exception):
    """A chamada não deu certo. A mensagem é para quem usa o app."""


def caminho(endpoint: str) -> str:
    return f"/serving-endpoints/{endpoint}/invocations"


def corpo(entradas: pd.DataFrame) -> dict:
    """O pedido no formato dataframe_split. Campo vazio vai como null, que o JSON aceita."""
    tabela = entradas.astype(object).where(entradas.notna(), None)
    return {"dataframe_split": {"columns": [str(coluna) for coluna in tabela.columns], "data": tabela.to_numpy().tolist()}}


def motivo(texto: str) -> str:
    """A parte da mensagem que diz o que corrigir. O MLflow repete os dados e o esquema antes dela."""
    final = texto.split("Error: ")[-1].strip()
    faltam = re.search(r"missing inputs \[(.*?)\]", final)
    if faltam:
        return "faltam as colunas " + ", ".join(nome.strip(" '\"") for nome in faltam.group(1).split(","))
    return final


def traduzir(erro: Exception, endpoint: str) -> str:
    """Mensagem para a pessoa, a partir do erro do SDK. Usa o código do erro, sem depender das classes do SDK."""
    codigo, classe, texto = str(getattr(erro, "error_code", "") or ""), type(erro).__name__, str(erro)
    if codigo in ("BAD_REQUEST", "INVALID_PARAMETER_VALUE") or classe in ("BadRequest", "InvalidParameterValue"):
        return f"O modelo recusou a entrada: {motivo(texto)}."
    if codigo in ("PERMISSION_DENIED", "UNAUTHENTICATED") or classe in ("PermissionDenied", "Unauthenticated"):
        return "O app não tem permissão para consultar o modelo. Confira o recurso do endpoint nas configurações do app."
    if codigo in ("RESOURCE_DOES_NOT_EXIST", "NOT_FOUND") or classe in ("NotFound", "ResourceDoesNotExist"):
        return f"O endpoint {endpoint} não foi encontrado. Ele é criado pelo job publicacao."
    if codigo in ("TEMPORARILY_UNAVAILABLE", "DEADLINE_EXCEEDED") or re.search(r"(?i)time(d)? ?out", f"{classe} {texto}"):
        return "O modelo demorou para responder. Se ele estava desligado, pode estar ligando: tente de novo em alguns segundos."
    return f"Não foi possível consultar o modelo: {texto[:300]}"


def prever(chamar: Chamar, entradas: pd.DataFrame, endpoint: str) -> tuple[pd.DataFrame, dict]:
    """Uma linha de resposta por aluno, na ordem do pedido, e a resposta como veio do endpoint."""
    try:
        resposta = chamar("POST", caminho(endpoint), body=corpo(entradas))
    except Exception as erro:  # cada problema vira uma mensagem para a pessoa
        raise ErroDoModelo(traduzir(erro, endpoint)) from erro
    return pd.DataFrame(resposta["predictions"], index=entradas.index)[SAIDAS], resposta


def versao_servida(chamar: Chamar, endpoint: str) -> str | None:
    """O modelo e a versão que o endpoint serve, ou None se o app não conseguir ler."""
    try:
        entidade = chamar("GET", f"/api/2.0/serving-endpoints/{endpoint}")["config"]["served_entities"][0]
        return f"{entidade['entity_name']}, versão {entidade['entity_version']}"
    except Exception:  # a versão é só uma informação a mais na tela
        return None
