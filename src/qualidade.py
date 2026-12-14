"""Checagens de qualidade da tabela prepared.

Cada checagem tem um tipo:
- bloqueante: a linha vai para a quarentena e não segue no pipeline;
- ajuste: o valor foi corrigido e a correção fica registrada;
- aviso: a linha segue, e a contagem fica registrada para acompanhamento;
- perfil: só mede (linhas, nulos por coluna, INDE conferível e distribuição das pedras em cada ano).
"""

from __future__ import annotations

import pandas as pd

from . import config
from .preparacao import INDICADORES, NOTAS

COLUNAS_ESCALA = INDICADORES + NOTAS + ["inde", "inde_ano_anterior"]

# Valores um pouco acima de 10 (10,002 e 10,01) são arredondamento da fonte e viram 10.
TOLERANCIA_ESCALA = 0.05

# Se mais que essa fração das linhas for para a quarentena, o job para antes de gravar a prepared.
LIMITE_QUARENTENA = 0.02

# Faixas plausíveis. Desde 2025 a escala vai da fase 0 (Alfa) à 10, mais a 11 (Casa Mágica),
# a 12 (universitários) e a 13 (formados).
IDADE_MINIMA, IDADE_MAXIMA = 5, 30
FASE_MAXIMA = {"ate_2024": 9, "desde_2025": 13}

# Pesos do INDE nos documentos da PEDE. A fórmula padrão vale até a fase 7 na escala antiga e até a
# fase 10 na nova. Na Casa Mágica, o ITP e o OE substituem o IPP e o IPV e vêm nessas colunas.
PESOS_INDE = {"ian": 0.1, "ida": 0.2, "ieg": 0.2, "iaa": 0.1, "ips": 0.1, "ipp": 0.1, "ipv": 0.2}
PESOS_INDE_CASA_MAGICA = {"ida": 0.5, "ieg": 0.1, "iaa": 0.1, "ips": 0.1, "ipp": 0.1, "ipv": 0.1}
ULTIMA_FASE_FORMULA_PADRAO = {"ate_2024": 7, "desde_2025": 10}
FASE_CASA_MAGICA = 11
TOLERANCIA_INDE = 0.02

# Colunas que, iguais no mesmo ano com RA diferente, indicam o mesmo aluno registrado duas vezes
CHAVE_ALUNO = ["ano", "genero", "ano_nascimento", "data_nascimento", "ano_ingresso"] + INDICADORES + ["inde"]

# Colunas cujos nulos são medidos a cada execução
COLUNAS_NULOS = ["genero", "idade", "ano_ingresso", "tipo_escola", "fase", "fase_ideal", "defasagem"] + INDICADORES + ["inde", "pedra"]
PEDRAS = ["Quartzo", "Ágata", "Ametista", "Topázio"]

COLUNAS_CHECAGENS = [
    ("id_execucao", "STRING", "Execução do job"),
    ("executado_em", "TIMESTAMP", "Momento da checagem, em UTC"),
    ("ano", "INT", "Ano da PEDE"),
    ("checagem", "STRING", "Nome da checagem"),
    ("tipo", "STRING", "bloqueante, ajuste, aviso ou perfil"),
    ("linhas", "INT", "Linhas afetadas ou contadas"),
    ("detalhe", "STRING", "O que a checagem verifica ou o que foi feito"),
]


def _registro(ano, checagem: str, tipo: str, linhas, detalhe: str) -> dict:
    return {"ano": int(ano), "checagem": checagem, "tipo": tipo, "linhas": int(linhas), "detalhe": detalhe}


def ajustar_escala(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Leva para 10 os valores entre 10 e 10 + tolerância."""
    df = df.copy()
    ajustes = []
    for coluna in COLUNAS_ESCALA:
        acima = (df[coluna] > 10) & (df[coluna] <= 10 + TOLERANCIA_ESCALA)
        for ano, linhas in df.loc[acima, "ano"].value_counts().sort_index().items():
            maximo = df.loc[acima & (df["ano"] == ano), coluna].max()
            ajustes.append(_registro(ano, f"arredondamento_acima_de_10:{coluna}", "ajuste", linhas,
                                     f"Valores até {maximo:.3f} viraram 10"))
        df.loc[acima, coluna] = 10.0
    return df, ajustes


def _mascara(serie) -> pd.Series:
    """Comparações com nulos do pandas viram False."""
    return pd.Series(serie).fillna(False).astype(bool)


def inde_pela_formula(df: pd.DataFrame) -> pd.Series:
    """INDE calculado com os pesos da fase do aluno.

    Fica nulo quando a fase não tem fórmula conhecida ou quando falta algum indicador (2022 não tem IPP).
    """
    padrao = _mascara(df["fase"] <= df["escala_fase"].map(ULTIMA_FASE_FORMULA_PADRAO))
    casa_magica = _mascara((df["escala_fase"] == "desde_2025") & (df["fase"] == FASE_CASA_MAGICA))
    calculado = pd.Series(float("nan"), index=df.index)
    for mascara, pesos in ((padrao, PESOS_INDE), (casa_magica, PESOS_INDE_CASA_MAGICA)):
        soma = sum(df[coluna].astype("float64") * peso for coluna, peso in pesos.items())
        calculado = calculado.mask(mascara, soma)
    return calculado


def perfil(df: pd.DataFrame) -> list[dict]:
    """Linhas, nulos por coluna, INDE conferível pela fórmula e distribuição das pedras em cada ano."""
    conferivel = df["inde"].notna() & inde_pela_formula(df).notna()
    registros = []
    for ano, grupo in df.groupby("ano"):
        total = len(grupo)
        registros.append(_registro(ano, "linhas_no_ano", "perfil", total, "Alunos no ano"))
        registros.append(_registro(ano, "inde_conferido_pela_formula", "perfil", conferivel[grupo.index].sum(),
                                   f"de {int(grupo['inde'].notna().sum())} linhas com INDE"))
        for coluna in COLUNAS_NULOS:
            nulos = int(grupo[coluna].isna().sum())
            registros.append(_registro(ano, f"nulos:{coluna}", "perfil", nulos, f"{nulos / total:.1%} das linhas"))
        com_pedra = int(grupo["pedra"].notna().sum())
        for pedra in PEDRAS:
            quantidade = int((grupo["pedra"] == pedra).sum())
            fracao = f"{quantidade / com_pedra:.1%} dos alunos com pedra" if com_pedra else "nenhum aluno com pedra"
            registros.append(_registro(ano, f"pedra:{pedra}", "perfil", quantidade, fracao))
    return registros


def checar(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Roda as checagens e separa as linhas aprovadas das que vão para a quarentena."""
    ra = df["ra"].fillna("").astype(str)
    fora_da_escala = pd.Series(False, index=df.index)
    for coluna in COLUNAS_ESCALA:
        fora_da_escala |= _mascara((df[coluna] < 0) | (df[coluna] > 10))

    bloqueantes = {
        "ra_invalido": (~ra.str.fullmatch(r"RA-\d+"), "RA vazio ou fora do padrão RA-número"),
        "ra_repetido_no_ano": (
            df.duplicated(["ano", "ra"], keep=False) & (ra != ""),
            "Mesmo RA mais de uma vez no mesmo ano",
        ),
        "valor_fora_de_0_a_10": (fora_da_escala, "Indicador, nota ou INDE fora da escala de 0 a 10"),
    }

    diferenca_idade = df["ano"] - df["ano_nascimento"] - df["idade"]
    fase_maxima = df["escala_fase"].map(FASE_MAXIMA)
    chave = df[CHAVE_ALUNO].astype(str).agg("|".join, axis=1)
    ras_com_a_mesma_chave = ra.groupby(chave).transform("nunique")
    tolerancia_inde = str(TOLERANCIA_INDE).replace(".", ",")
    avisos = {
        "pedra_diferente_do_corte_de_quartzo": (
            df["pedra"].notna() & df["inde"].notna()
            & ((df["pedra"] == "Quartzo") != (df["inde"] < config.CORTE_QUARTZO)),
            f"Pedra Quartzo sem INDE abaixo de {config.CORTE_QUARTZO:g}, ou o contrário",
        ),
        "idade_incoerente_com_nascimento": (
            ~diferenca_idade.isin([0, 1]) & diferenca_idade.notna(),
            "Idade diferente de ano da PEDE menos ano de nascimento (tolerância de 1 ano)",
        ),
        "idade_fora_da_faixa": (
            (df["idade"] < IDADE_MINIMA) | (df["idade"] > IDADE_MAXIMA),
            f"Idade fora de {IDADE_MINIMA} a {IDADE_MAXIMA} anos",
        ),
        "ano_ingresso_fora_da_faixa": (
            (df["ano_ingresso"] > df["ano"]) | (df["ano_ingresso"] < df["ano_nascimento"]),
            "Ano de ingresso depois do ano da PEDE ou antes do nascimento",
        ),
        "fase_fora_da_escala": (
            (df["fase"] < 0) | (df["fase"] > fase_maxima) | (df["fase_ideal"] < 0) | (df["fase_ideal"] > fase_maxima),
            "Fase ou fase ideal fora da escala do ano (0 a 9 até 2024, 0 a 13 desde 2025)",
        ),
        "defasagem_diferente_de_fase_menos_ideal": (
            df["defasagem"] != (df["fase"] - df["fase_ideal"]),
            "Defasagem da planilha diferente de fase menos fase ideal",
        ),
        "possivel_aluno_repetido": (
            df["inde"].notna() & (ras_com_a_mesma_chave > 1),
            "Gênero, nascimento, ano de ingresso, indicadores e INDE iguais aos de outro RA no mesmo ano",
        ),
        "inde_diferente_da_formula": (
            (df["inde"] - inde_pela_formula(df)).abs() > TOLERANCIA_INDE,
            f"INDE diferente da fórmula da PEDE em mais de {tolerancia_inde} (a Casa Mágica tem fórmula própria)",
        ),
    }

    registros = []
    anos = sorted(df["ano"].dropna().unique())
    for tipo, checagens in (("bloqueante", bloqueantes), ("aviso", avisos)):
        for nome, (mascara, detalhe) in checagens.items():
            mascara = _mascara(mascara)
            for ano in anos:
                registros.append(_registro(ano, nome, tipo, (mascara & (df["ano"] == ano)).sum(), detalhe))
    registros += perfil(df)

    reprovada = pd.Series(False, index=df.index)
    motivos = pd.Series("", index=df.index)
    for nome, (mascara, _) in bloqueantes.items():
        mascara = _mascara(mascara)
        reprovada |= mascara
        motivos = motivos.where(~mascara, motivos + "; " + nome)

    aprovadas = df[~reprovada].reset_index(drop=True)
    quarentena = df[reprovada].assign(motivo=motivos[reprovada].str.lstrip("; ")).reset_index(drop=True)
    return aprovadas, quarentena, registros


def excede_limite(linhas_quarentena: int, linhas_total: int) -> bool:
    return linhas_total == 0 or linhas_quarentena / linhas_total > LIMITE_QUARENTENA
