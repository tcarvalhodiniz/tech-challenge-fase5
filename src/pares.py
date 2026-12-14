"""Pares de anos seguidos do mesmo aluno, com o alvo do modelo.

Cada par junta os indicadores de um ano (origem) com a pedra do ano seguinte (destino). As entradas
do modelo saem só do ano de origem. A definição do problema está em docs/problema.md.
"""

from __future__ import annotations

import pandas as pd

from . import config, preparacao
from .preparacao import casa_magica

# O RA é o mesmo de 2022 a 2024 e recomeça em 2025
ANO_NOVA_NUMERACAO = 2025

# O INDE de 2024 aparece na aba de 2024 e na de 2025. A tolerância cobre a diferença de casas
# decimais entre o texto de uma aba e o número da outra.
TOLERANCIA_LIGACAO = 0.001

# Identificadores e datas que não passam da prepared para os pares
FORA_DOS_PARES = ("ano", "ra", "ano_nascimento", "data_nascimento", "_linha")

COLUNAS = (
    [
        ("id_aluno", "STRING", "Aluno nos quatro anos: A-n é o RA-n de 2022 a 2024; B-n é o RA-n de quem só aparece em 2025"),
        ("ano", "INT", "Ano de origem, de onde saem as entradas do modelo"),
        ("conjunto", "STRING", "treino (origem em 2022 e 2023) ou teste (origem em 2024)"),
    ]
    + [coluna for coluna in preparacao.COLUNAS if coluna[0] not in FORA_DOS_PARES]
    + [
        ("_linha", "INT", "Linha do aluno na aba do ano de origem"),
        ("ano_destino", "INT", "Ano seguinte. Daqui para baixo, nada pode ser entrada do modelo"),
        ("inde_destino", "DOUBLE", "INDE do ano seguinte"),
        ("pedra_destino", "STRING", "Pedra do ano seguinte, como publicada na planilha"),
        ("alvo", "INT", "1 se o aluno está em Quartzo no ano seguinte, 0 se está em outra pedra"),
        ("_linha_destino", "INT", "Linha do aluno na aba do ano seguinte"),
    ]
)
NOMES = [nome for nome, _, _ in COLUNAS]
COLUNAS_DESTINO = ("ano_destino", "inde_destino", "pedra_destino", "alvo", "_linha_destino")

COLUNAS_FUNIL = [
    ("ano", "INT", "Ano de origem"),
    ("conjunto", "STRING", "treino ou teste"),
    ("ordem", "INT", "Ordem da etapa"),
    ("etapa", "STRING", "Filtro aplicado sobre a etapa anterior"),
    ("alunos", "INT", "Alunos que restam depois da etapa"),
]


def conjunto_do_ano(ano: int) -> str:
    return "treino" if ano in config.ANOS_TREINO else "teste"


def populacao(df: pd.DataFrame) -> pd.Series:
    """Alunos para quem o modelo vale: têm INDE no ano e não estão na Casa Mágica."""
    return df["inde"].notna() & ~casa_magica(df)


def identificar_alunos(prepared: pd.DataFrame) -> pd.Series:
    """Um id por aluno que vale para os quatro anos.

    De 2022 a 2024 o id vem do RA. O aluno de 2025 recebe o id de 2024 quando o gênero, a data de
    nascimento e o INDE de 2024 são iguais nas duas abas. Se mais de um aluno de 2024 servir, a
    ligação fica em aberto e o aluno entra como novo.
    """
    numero = prepared["ra"].str.extract(r"(\d+)$", expand=False)
    nova = prepared["ano"] >= ANO_NOVA_NUMERACAO
    ids = ("A-" + numero).where(~nova, "B-" + numero)

    chave = ["genero", "data_nascimento"]
    antes = prepared.loc[(prepared["ano"] == ANO_NOVA_NUMERACAO - 1) & prepared["inde"].notna(), chave + ["inde"]]
    antes = antes.assign(id_2024=ids[antes.index]).dropna(subset=chave)
    depois = prepared.loc[(prepared["ano"] == ANO_NOVA_NUMERACAO) & prepared["inde_ano_anterior"].notna(), chave + ["inde_ano_anterior"]]
    depois = depois.rename_axis("posicao").reset_index().dropna(subset=chave)

    candidatos = depois.merge(antes, on=chave)
    iguais = candidatos[(candidatos["inde_ano_anterior"] - candidatos["inde"]).abs() < TOLERANCIA_LIGACAO]
    unicos = iguais.drop_duplicates("posicao", keep=False)
    ids.loc[unicos["posicao"]] = unicos["id_2024"].to_numpy()
    return ids.rename("id_aluno")


def _um_registro_por_aluno(destino: pd.DataFrame) -> pd.DataFrame:
    """Se o aluno aparece mais de uma vez no ano, fica um registro quando a pedra é a mesma e nenhum quando não é."""
    pedras = destino.groupby("id_aluno")["pedra"].transform(lambda p: p.nunique(dropna=False))
    return destino[pedras == 1].sort_values("_linha").drop_duplicates("id_aluno")


def conferir(pares: pd.DataFrame, prepared: pd.DataFrame) -> dict[str, int]:
    """Conta os pares com problema em cada conferência. Todas precisam dar zero antes da gravação."""
    # A aba do ano seguinte registra o INDE do ano anterior: ele tem de ser o INDE da origem do par
    registrado = pares[["ano_destino", "_linha_destino", "inde"]].merge(
        prepared[["ano", "_linha", "inde_ano_anterior"]], left_on=["ano_destino", "_linha_destino"], right_on=["ano", "_linha"], how="left"
    )
    diferenca = (registrado["inde"] - registrado["inde_ano_anterior"]).abs()
    quartzo = (pares["pedra_destino"] == "Quartzo").astype(int)
    return {
        "aluno repetido no mesmo ano": int(pares.duplicated(["id_aluno", "ano"]).sum()),
        "destino diferente do ano seguinte": int((pares["ano_destino"] != pares["ano"] + 1).sum()),
        "origem sem INDE": int(pares["inde"].isna().sum()),
        "alvo diferente da pedra do ano seguinte": int((pares["alvo"].astype(int) != quartzo).sum()),
        "INDE da origem diferente do registrado na aba seguinte": int((~(diferenca < TOLERANCIA_LIGACAO)).sum()),
    }


def montar_pares(prepared: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pares de todos os anos seguidos e o funil que mostra quem ficou de fora em cada etapa."""
    base = prepared.assign(id_aluno=identificar_alunos(prepared))
    partes, funil = [], []
    for ano in config.ANOS[:-1]:
        origem = base[base["ano"] == ano]
        destino = _um_registro_por_aluno(base[base["ano"] == ano + 1])
        destino = destino.assign(na_casa_magica=casa_magica(destino))
        destino = destino[["id_aluno", "inde", "pedra", "na_casa_magica", "_linha"]].rename(
            columns={"inde": "inde_destino", "pedra": "pedra_destino", "_linha": "_linha_destino"}
        )

        com_inde = origem[populacao(origem)]
        presentes = com_inde.merge(destino, on="id_aluno", validate="one_to_one")
        com_pedra = presentes[presentes["pedra_destino"].notna()]
        validos = com_pedra[~com_pedra["na_casa_magica"]]
        pares = validos.assign(
            conjunto=conjunto_do_ano(ano),
            ano_destino=ano + 1,
            alvo=(validos["pedra_destino"] == "Quartzo").astype("Int64"),
        )
        partes.append(pares[NOMES])

        etapas = [
            ("alunos na aba do ano", len(origem)),
            ("com INDE no ano", len(com_inde)),
            ("presentes no ano seguinte", len(presentes)),
            ("com pedra no ano seguinte", len(com_pedra)),
            ("fora da Casa Mágica no ano seguinte (pares válidos)", len(validos)),
            ("em Quartzo no ano seguinte", int(pares["alvo"].sum())),
        ]
        funil += [
            {"ano": ano, "conjunto": conjunto_do_ano(ano), "ordem": i, "etapa": etapa, "alunos": alunos}
            for i, (etapa, alunos) in enumerate(etapas, start=1)
        ]
    return pd.concat(partes, ignore_index=True), pd.DataFrame(funil)
