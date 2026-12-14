"""Leitura da planilha da PEDE e montagem das tabelas raw.

A raw guarda cada aba como veio, com todas as células em texto. Só saem as colunas com nome
de aluno ou de avaliador, e os nomes das colunas passam para o padrão aceito pelo Delta.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime, timezone

import pandas as pd

from . import config

# Nome do aluno (já anonimizado na fonte) e nome dos avaliadores (nomes reais na aba de 2025)
PADRAO_DADOS_PESSOAIS = re.compile(r"^\s*(nome|avaliador)", re.IGNORECASE)

# Colunas de controle acrescentadas em toda tabela raw: (nome, tipo, descrição)
COLUNAS_CONTROLE = [
    ("_linha", "INT", "Linha na aba de origem"),
    ("_arquivo", "STRING", "Arquivo de origem"),
    ("_aba", "STRING", "Aba de origem"),
    ("_sha256", "STRING", "Hash SHA-256 do arquivo de origem"),
    ("_id_execucao", "STRING", "Execução do job que gravou a linha"),
    ("_ingerido_em", "TIMESTAMP", "Momento da gravação, em UTC"),
]


def sha256_arquivo(caminho: str) -> str:
    """Hash SHA-256 de um arquivo, lido em blocos."""
    resumo = hashlib.sha256()
    with open(caminho, "rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def sem_acento(texto: str) -> str:
    decomposto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in decomposto if not unicodedata.combining(c))


def nome_coluna(original) -> str:
    """Nome de coluna aceito pelo Delta: 'Instituição de ensino' vira 'instituicao_de_ensino'."""
    texto = sem_acento(str(original)).lower()
    return re.sub(r"[^a-z0-9]+", "_", texto).strip("_")


def ler_aba(caminho: str, ano: int) -> pd.DataFrame:
    """Lê a aba de um ano com todas as células como texto, do jeito que estão na planilha."""
    return pd.read_excel(caminho, sheet_name=config.ABAS[ano], dtype=str)


def montar_raw(
    planilha: pd.DataFrame,
    ano: int,
    sha256: str,
    id_execucao: str,
    ingerido_em: datetime | None = None,
) -> tuple[pd.DataFrame, list[tuple[str, str, str]], list[str]]:
    """Prepara a aba para a tabela raw.

    Devolve a tabela, a lista de colunas (nome, tipo, comentário com o nome original) e os
    nomes das colunas descartadas por terem dados pessoais.
    """
    descartadas = [str(c) for c in planilha.columns if PADRAO_DADOS_PESSOAIS.match(str(c))]
    tabela = planilha.drop(columns=descartadas)

    novos = [nome_coluna(c) for c in tabela.columns]
    repetidos = sorted({n for n in novos if novos.count(n) > 1})
    if repetidos or "" in novos:
        raise ValueError(f"Nomes de coluna inválidos na aba de {ano} depois da padronização: {repetidos}")
    originais = dict(zip(novos, map(str, tabela.columns)))

    tabela = tabela.set_axis(novos, axis=1).reset_index(drop=True)
    tabela = tabela.astype(object).where(tabela.notna(), None)
    tabela["_linha"] = range(2, len(tabela) + 2)  # a linha 1 da aba é o cabeçalho
    tabela["_arquivo"] = config.ARQUIVO_BASE
    tabela["_aba"] = config.ABAS[ano]
    tabela["_sha256"] = sha256
    tabela["_id_execucao"] = id_execucao
    tabela["_ingerido_em"] = ingerido_em or datetime.now(timezone.utc)

    colunas = [(n, "STRING", f"Coluna original: {originais[n]}") for n in novos]
    return tabela, colunas + COLUNAS_CONTROLE, descartadas
