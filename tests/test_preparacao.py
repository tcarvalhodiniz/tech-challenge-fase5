from datetime import date

import pandas as pd
import pytest

from src import preparacao as prep


@pytest.mark.parametrize(
    "valor, esperado",
    [("7", 7), ("ALFA", 0), ("FASE 3", 3), ("3B", 3), ("11A", 11), ("9", 9), (None, None), ("xyz", None)],
)
def test_numero_da_fase(valor, esperado):
    assert prep.numero_da_fase(valor) == esperado


@pytest.mark.parametrize(
    "valor, esperado",
    [
        ("ALFA  (2º e 3º ano)", 0),
        ("Fase 1 (3° e 4° ano)", 1),
        ("Fase 8 (Universitários)", 8),
        ("Fase 11 (Casa Mágica)", 11),
    ],
)
def test_numero_da_fase_ideal(valor, esperado):
    assert prep.numero_da_fase_ideal(valor) == esperado


@pytest.mark.parametrize(
    "valor, esperado",
    [("8", 8), ("12", 12), ("1900-01-08 00:00:00", 8), ("1900-01-21 00:00:00", 21), (None, None)],
)
def test_converter_idade(valor, esperado):
    assert prep.converter_idade(valor) == esperado


def test_data_de_2023_em_texto_americano():
    assert prep.converter_data_nascimento("6/17/2015", 2023) == date(2015, 6, 17)


def test_data_de_2023_do_excel_e_destrocada():
    assert prep.converter_data_nascimento("2015-12-03 00:00:00", 2023) == date(2015, 3, 12)


def test_data_de_2024_do_excel_fica_como_esta():
    assert prep.converter_data_nascimento("2015-12-03 00:00:00", 2024) == date(2015, 12, 3)


def test_data_invalida_vira_nulo():
    assert prep.converter_data_nascimento("13/45/2015", 2023) is None


@pytest.mark.parametrize(
    "valor, esperado",
    [("Menina", "F"), ("Feminino", "F"), ("Menino", "M"), ("Masculino", "M"), ("outro", None)],
)
def test_padronizar_genero(valor, esperado):
    assert prep.padronizar_genero(valor) == esperado


@pytest.mark.parametrize(
    "valor, esperado",
    [("Agata", "Ágata"), ("Ágata", "Ágata"), ("Topázio", "Topázio"), ("INCLUIR", None)],
)
def test_padronizar_pedra(valor, esperado):
    assert prep.padronizar_pedra(valor) == esperado


@pytest.mark.parametrize(
    "valor, esperado",
    [
        ("Escola Pública", "publica"),
        ("Pública", "publica"),
        ("Rede Decisão", "privada"),
        ("Escola JP II", "privada"),
        ("Privada - Programa de apadrinhamento", "privada"),
        ("Concluiu o 3º EM", "concluiu_em"),
        ("Bolsista Universitário *Formado (a)", "universitario"),
        ("Nenhuma das opções acima", "outra"),
    ],
)
def test_padronizar_tipo_escola(valor, esperado):
    assert prep.padronizar_tipo_escola(valor) == esperado


def _raw(ano, *linhas):
    """Raw mínima de um ano; cada linha sobrescreve os valores padrão."""
    if ano == 2022:
        padrao = {
            "ra": "RA-1", "fase": "7", "fase_ideal": "Fase 7 (3º EM)", "defas": "0",
            "ano_nasc": "2003", "idade_22": "19", "genero": "Menina", "ano_ingresso": "2016",
            "instituicao_de_ensino": "Escola Pública", "no_av": "4", "pedra_21": "Ametista",
            "pedra_22": "Quartzo", "inde_22": "5.783", "iaa": "8.3", "ieg": "4.1", "ips": "5.6",
            "ida": "4", "ipv": "7.278", "ian": "10", "matem": "2.7", "portug": "3.5", "ingles": None,
        }
    else:
        padrao = {
            "ra": "RA-861", "fase": "FASE 3", "fase_ideal": "Fase 3 (7° e 8° ano)", "defasagem": "0",
            "data_de_nasc": "6/17/2015", "idade": "8", "genero": "Feminino", "ano_ingresso": "2023",
            "instituicao_de_ensino": "Pública", "no_av": "2", f"inde_{ano}": "9.31095",
            f"pedra_{ano}": "Topázio", f"inde_{(ano - 1) % 100}": None, f"pedra_{(ano - 1) % 100}": None,
            "iaa": "9.5", "ieg": "10", "ips": "8.13", "ipp": "8.4375", "ida": "9.6", "ipv": "8.92",
            "ian": "10", "mat": "9.8", "por": "9.4", "ing": None,
        }
    tabela = pd.DataFrame([{**padrao, **linha} for linha in linhas])
    tabela["_linha"] = range(2, len(tabela) + 2)
    return tabela


def test_preparar_2023_corrige_data_e_idade():
    raw = _raw(2023, {}, {"ra": "RA-862", "data_de_nasc": "2014-05-03 00:00:00", "idade": "1900-01-09 00:00:00",
                          "inde_22": "7.5", "pedra_22": "Ametista"})
    p, ajustes = prep.preparar_ano(raw, 2023)

    assert list(p.columns) == prep.NOMES
    assert p.loc[0, "data_nascimento"] == date(2015, 6, 17)
    assert p.loc[1, "data_nascimento"] == date(2014, 3, 5)
    assert p.loc[1, "idade"] == 9
    assert p.loc[1, "inde_ano_anterior"] == 7.5
    assert p.loc[0, "pedra"] == "Topázio"
    assert p["escala_fase"].unique().tolist() == ["ate_2024"]
    nomes = {a["checagem"] for a in ajustes}
    assert {"data_nascimento_dia_e_mes_trocados", "idade_formatada_como_data"} <= nomes


def test_preparar_2022_usa_os_nomes_antigos():
    p, _ = prep.preparar_ano(_raw(2022, {}), 2022)

    assert p.loc[0, "inde"] == 5.783
    assert p.loc[0, "pedra"] == "Quartzo"
    assert p.loc[0, "pedra_ano_anterior"] == "Ametista"
    assert p.loc[0, "ano_nascimento"] == 2003
    assert p.loc[0, "data_nascimento"] is None
    assert pd.isna(p.loc[0, "ipp"])
    assert p.loc[0, "genero"] == "F"


def test_preparar_2025_marca_a_escala_nova():
    p, _ = prep.preparar_ano(_raw(2025, {"fase": "11A", "fase_ideal": "Fase 11 (Casa Mágica)"}), 2025)

    assert p.loc[0, "fase"] == 11
    assert p.loc[0, "escala_fase"] == "desde_2025"


def test_preparar_sem_coluna_obrigatoria_para():
    with pytest.raises(KeyError):
        prep.preparar_ano(_raw(2023, {}).drop(columns=["ipv"]), 2023)


def test_preparar_registra_valor_nao_reconhecido():
    _, ajustes = prep.preparar_ano(_raw(2024, {"inde_2024": "INCLUIR", "pedra_2024": "INCLUIR"}), 2024)

    nao_reconhecidos = {a["checagem"]: a["linhas"] for a in ajustes if a["checagem"].startswith("valor_nao")}
    assert nao_reconhecidos == {"valor_nao_reconhecido:inde": 1, "valor_nao_reconhecido:pedra": 1}
