"""Padronização das abas da PEDE em uma tabela única, com um registro por aluno e ano.

Cada ano veio com nomes de coluna, rótulos e formatos diferentes. As regras abaixo foram
conferidas na planilha de 2022 a 2025 e estão descritas em docs/dados.md.
"""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

from . import config
from .ingestao import sem_acento

# Em 2025 a escala de fases mudou: passou a ter uma fase por ano escolar (0 a 10), mais as fases 11 a 13.
ANO_ESCALA_NOVA = 2025
FASE_CASA_MAGICA = 11

# Na aba de 2023, as datas de nascimento que o Excel reconheceu como data vieram com dia e mês
# trocados. As outras vieram como texto no formato M/D/AAAA.
ANOS_DATA_DIA_MES_TROCADOS = (2023,)

PEDRAS = {"quartzo": "Quartzo", "agata": "Ágata", "ametista": "Ametista", "topazio": "Topázio"}
GENEROS = {"menina": "F", "feminino": "F", "menino": "M", "masculino": "M"}

INDICADORES = [i.lower() for i in config.INDICADORES]
NOTAS = ["nota_mat", "nota_por", "nota_ing"]

# Dicionário da tabela prepared: (nome, tipo, descrição)
COLUNAS = [
    ("ano", "INT", "Ano da PEDE"),
    ("ra", "STRING", "Registro do aluno na aba do ano. Em 2025 a numeração recomeça"),
    ("genero", "STRING", "F ou M"),
    ("ano_nascimento", "INT", "Ano de nascimento"),
    ("data_nascimento", "DATE", "Data de nascimento (2023 a 2025), usada só para ligar 2024 a 2025"),
    ("idade", "INT", "Idade informada na planilha"),
    ("ano_ingresso", "INT", "Ano de entrada na Passos Mágicos. Em 2024 e 2025, quem entrou antes de 2021 aparece como 2021"),
    ("tipo_escola", "STRING", "publica, privada, concluiu_em, universitario ou outra"),
    ("escala_fase", "STRING", "ate_2024 (fases 0 a 9) ou desde_2025 (fases 0 a 13)"),
    ("fase", "INT", "Fase do aluno, 0 para ALFA, na escala do ano"),
    ("fase_ideal", "INT", "Fase ideal para a idade, 0 para ALFA, na escala do ano"),
    ("defasagem", "INT", "Fase menos fase ideal, como veio na planilha"),
    ("n_avaliacoes", "INT", "Número de avaliações do aluno no ano"),
    ("iaa", "DOUBLE", "Indicador de autoavaliação"),
    ("ieg", "DOUBLE", "Indicador de engajamento"),
    ("ips", "DOUBLE", "Indicador psicossocial"),
    ("ipp", "DOUBLE", "Indicador psicopedagógico. Não existe em 2022; na fase 11 de 2025 (Casa Mágica) traz o ITP"),
    ("ida", "DOUBLE", "Indicador de desempenho acadêmico"),
    ("ipv", "DOUBLE", "Indicador de ponto de virada. Na fase 11 de 2025 (Casa Mágica) traz o OE"),
    ("ian", "DOUBLE", "Indicador de adequação de nível"),
    ("nota_mat", "DOUBLE", "Nota de matemática"),
    ("nota_por", "DOUBLE", "Nota de português"),
    ("nota_ing", "DOUBLE", "Nota de inglês (só parte dos alunos tem)"),
    ("inde", "DOUBLE", "Índice de desenvolvimento educacional do ano"),
    ("pedra", "STRING", "Quartzo, Ágata, Ametista ou Topázio"),
    ("inde_ano_anterior", "DOUBLE", "INDE do ano anterior, como registrado na aba do ano"),
    ("pedra_ano_anterior", "STRING", "Pedra do ano anterior, como registrada na aba do ano"),
    ("_linha", "INT", "Linha na aba de origem, para rastrear até a tabela raw"),
]
NOMES = [nome for nome, _, _ in COLUNAS]


def _chave(valor) -> str | None:
    """Texto sem acento, minúsculo e com espaços simples; None para vazio."""
    if valor is None or (not isinstance(valor, str) and pd.isna(valor)):
        return None
    texto = re.sub(r"\s+", " ", sem_acento(str(valor))).strip().lower()
    return texto or None


def padronizar_genero(valor) -> str | None:
    return GENEROS.get(_chave(valor))


def padronizar_pedra(valor) -> str | None:
    """'Agata' e 'Ágata' viram 'Ágata'; 'INCLUIR' (aluno sem avaliação) vira nulo."""
    return PEDRAS.get(_chave(valor))


def padronizar_tipo_escola(valor) -> str | None:
    """Agrupa as categorias de instituição de ensino, que mudaram entre 2022 e 2023."""
    texto = _chave(valor)
    if texto is None:
        return None
    if "publica" in texto:
        return "publica"
    # Em 2022 as escolas particulares parceiras aparecem pelo nome
    if "privada" in texto or texto in ("rede decisao", "escola jp ii"):
        return "privada"
    if "concluiu" in texto:
        return "concluiu_em"
    if "universitario" in texto:
        return "universitario"
    if "nenhuma" in texto:
        return "outra"
    return None


def numero_da_fase(valor) -> int | None:
    """'7' (2022), 'FASE 3' (2023), '3B' (2024 e 2025). ALFA é a fase 0."""
    texto = _chave(valor)
    if texto is None:
        return None
    if texto.startswith("alfa"):
        return 0
    achado = re.fullmatch(r"(?:fase ?)?(\d{1,2})(?:\.0+)? ?[a-z]?", texto)
    return int(achado.group(1)) if achado else None


def numero_da_fase_ideal(valor) -> int | None:
    """'ALFA (1° e 2° ano)' é 0; 'Fase 8 (Universitários)' é 8."""
    texto = _chave(valor)
    if texto is None:
        return None
    if texto.startswith("alfa"):
        return 0
    achado = re.match(r"fase ?(\d{1,2})\b", texto)
    return int(achado.group(1)) if achado else None


def converter_idade(valor) -> int | None:
    """Em 2023 parte das idades veio formatada como data: 1900-01-08 quer dizer 8 anos."""
    texto = _chave(valor)
    if texto is None:
        return None
    como_data = re.match(r"(1900)-(\d{2})-(\d{2})", texto)
    if como_data:
        # No Excel, o número N formatado como data vira o dia N contado a partir de 1900-01-01
        return (date(*map(int, como_data.groups())) - date(1899, 12, 31)).days
    try:
        return int(round(float(texto)))
    except ValueError:
        return None


def converter_data_nascimento(valor, ano: int) -> date | None:
    """Data de nascimento a partir do texto da planilha.

    'M/D/AAAA' é texto no formato americano. 'AAAA-MM-DD ...' é data do Excel; na aba de
    2023 ela veio com dia e mês trocados.
    """
    texto = _chave(valor)
    if texto is None:
        return None
    try:
        americano = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", texto)
        if americano:
            mes, dia, ano_nasc = map(int, americano.groups())
            return date(ano_nasc, mes, dia)
        excel = re.match(r"(\d{4})-(\d{2})-(\d{2})", texto)
        if excel:
            ano_nasc, mes, dia = map(int, excel.groups())
            if ano in ANOS_DATA_DIA_MES_TROCADOS:
                mes, dia = dia, mes
            return date(ano_nasc, mes, dia)
    except ValueError:
        return None
    return None


def casa_magica(df: pd.DataFrame) -> pd.Series:
    """Alunos da Casa Mágica, que deixaram os programas regulares e têm outra fórmula de INDE."""
    na_fase = (df["fase"] == FASE_CASA_MAGICA).fillna(False).astype(bool)
    return (df["escala_fase"] == "desde_2025") & na_fase


def _inteiro(serie: pd.Series) -> pd.Series:
    return pd.to_numeric(serie, errors="coerce").round().astype("Int64")


def _decimal(serie: pd.Series) -> pd.Series:
    return pd.to_numeric(serie, errors="coerce").astype("float64")


def _fontes(ano: int) -> list[tuple[str, list[str], bool]]:
    """De qual coluna da raw sai cada coluna da prepared: (destino, candidatas, obrigatória).

    A primeira candidata que existir na aba é usada. Em 2022 os nomes eram outros
    ('INDE 22', 'Defas', 'Matem'); de 2023 em diante o INDE do ano é 'INDE 2023' e a aba
    também traz o INDE do ano anterior ('INDE 22').
    """
    aa, anterior = ano % 100, ano - 1
    return [
        ("ra", ["ra"], True),
        ("genero", ["genero"], True),
        ("data_nascimento", ["data_de_nasc"], False),
        ("ano_nascimento", ["ano_nasc"], False),
        ("idade", ["idade", f"idade_{aa}"], True),
        ("ano_ingresso", ["ano_ingresso"], True),
        ("tipo_escola", ["instituicao_de_ensino"], True),
        ("fase", ["fase"], True),
        ("fase_ideal", ["fase_ideal"], True),
        ("defasagem", ["defasagem", "defas"], True),
        ("n_avaliacoes", ["no_av"], True),
        ("iaa", ["iaa"], True),
        ("ieg", ["ieg"], True),
        ("ips", ["ips"], True),
        ("ipp", ["ipp"], False),
        ("ida", ["ida"], True),
        ("ipv", ["ipv"], True),
        ("ian", ["ian"], True),
        ("nota_mat", ["mat", "matem"], True),
        ("nota_por", ["por", "portug"], True),
        ("nota_ing", ["ing", "ingles"], True),
        ("inde", [f"inde_{ano}", f"inde_{aa}"], True),
        ("pedra", [f"pedra_{ano}", f"pedra_{aa}"], True),
        ("inde_ano_anterior", [f"inde_{anterior}", f"inde_{anterior % 100}"], False),
        ("pedra_ano_anterior", [f"pedra_{anterior}", f"pedra_{anterior % 100}"], False),
    ]


def preparar_ano(raw: pd.DataFrame, ano: int) -> tuple[pd.DataFrame, list[dict]]:
    """Converte a raw de um ano para o formato da prepared.

    Devolve a tabela e a lista de ajustes feitos, para o registro das checagens.
    """
    origem: dict[str, str | None] = {}
    for destino, candidatas, obrigatoria in _fontes(ano):
        achada = next((c for c in candidatas if c in raw.columns), None)
        if achada is None and obrigatoria:
            raise KeyError(f"A aba de {ano} não tem a coluna de {destino} (procurei {candidatas})")
        origem[destino] = achada
    if origem["data_nascimento"] is None and origem["ano_nascimento"] is None:
        raise KeyError(f"A aba de {ano} não tem data nem ano de nascimento")

    def bruto(destino: str) -> pd.Series:
        coluna = origem.get(destino)
        if coluna is None:
            return pd.Series(None, index=raw.index, dtype=object)
        return raw[coluna]

    p = pd.DataFrame(index=raw.index)
    p["ano"] = pd.Series(ano, index=raw.index, dtype="Int64")
    p["ra"] = bruto("ra").map(_chave).str.upper()
    p["genero"] = bruto("genero").map(padronizar_genero)
    p["data_nascimento"] = bruto("data_nascimento").map(lambda v: converter_data_nascimento(v, ano))
    ano_da_data = p["data_nascimento"].map(lambda d: d.year if d else None).astype("Int64")
    p["ano_nascimento"] = _inteiro(bruto("ano_nascimento")).fillna(ano_da_data)
    p["idade"] = bruto("idade").map(converter_idade).astype("Int64")
    p["ano_ingresso"] = _inteiro(bruto("ano_ingresso"))
    p["tipo_escola"] = bruto("tipo_escola").map(padronizar_tipo_escola)
    p["escala_fase"] = "desde_2025" if ano >= ANO_ESCALA_NOVA else "ate_2024"
    p["fase"] = bruto("fase").map(numero_da_fase).astype("Int64")
    p["fase_ideal"] = bruto("fase_ideal").map(numero_da_fase_ideal).astype("Int64")
    p["defasagem"] = _inteiro(bruto("defasagem"))
    p["n_avaliacoes"] = _inteiro(bruto("n_avaliacoes"))
    for coluna in INDICADORES + NOTAS + ["inde", "inde_ano_anterior"]:
        p[coluna] = _decimal(bruto(coluna))
    p["pedra"] = bruto("pedra").map(padronizar_pedra)
    p["pedra_ano_anterior"] = bruto("pedra_ano_anterior").map(padronizar_pedra)
    p["_linha"] = _inteiro(raw["_linha"]) if "_linha" in raw.columns else pd.NA
    p = p[NOMES]

    ajustes: list[dict] = []

    def anotar(checagem: str, linhas: int, detalhe: str) -> None:
        if linhas:
            ajustes.append({"ano": ano, "checagem": checagem, "tipo": "ajuste", "linhas": int(linhas), "detalhe": detalhe})

    texto_nasc = bruto("data_nascimento").map(lambda v: _chave(v) or "")
    if ano in ANOS_DATA_DIA_MES_TROCADOS:
        anotar(
            "data_nascimento_dia_e_mes_trocados",
            texto_nasc.str.match(r"\d{4}-\d{2}-\d{2}").sum(),
            "Datas lidas pelo Excel com dia e mês invertidos; destroquei",
        )
    anotar(
        "idade_formatada_como_data",
        bruto("idade").map(lambda v: _chave(v) or "").str.startswith("1900-").sum(),
        "Idade gravada como data 1900-01-DD; usei o dia como idade",
    )

    # Valor preenchido na planilha que não virou um valor válido na prepared
    for destino, coluna in origem.items():
        if coluna is None or destino in ("ra",):
            continue
        perdidos = raw[coluna].notna() & p[destino].isna()
        if perdidos.any():
            exemplos = raw.loc[perdidos, coluna].astype(str).value_counts().head(3)
            detalhe = ", ".join(f"'{v}' ({n})" for v, n in exemplos.items())
            anotar(f"valor_nao_reconhecido:{destino}", perdidos.sum(), f"Virou nulo: {detalhe}")

    return p.reset_index(drop=True), ajustes
