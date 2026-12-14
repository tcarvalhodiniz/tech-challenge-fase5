"""Testes com a planilha da PEDE. Rodam só se o arquivo estiver em data/ (pasta fora do Git)."""

from pathlib import Path

import pandas as pd
import pytest

from src import config, ingestao, preparacao, qualidade

ARQUIVO = Path(__file__).resolve().parents[1] / "data" / config.ARQUIVO_BASE
pytestmark = pytest.mark.skipif(not ARQUIVO.exists(), reason="planilha da PEDE não está em data/")


@pytest.fixture(scope="module")
def prepared():
    partes = []
    for ano in config.ANOS:
        raw, _, _ = ingestao.montar_raw(ingestao.ler_aba(str(ARQUIVO), ano), ano, "x", "teste")
        assert not [c for c in raw.columns if c.startswith(("nome", "avaliador"))]
        partes.append(preparacao.preparar_ano(raw, ano)[0])
    return pd.concat(partes, ignore_index=True)


def test_hash_da_planilha():
    assert ingestao.sha256_arquivo(str(ARQUIVO)) == config.SHA256_BASE


def test_linhas_por_ano(prepared):
    assert prepared.groupby("ano").size().to_dict() == {2022: 860, 2023: 1014, 2024: 1156, 2025: 1062}


def test_datas_de_2023_batem_com_as_de_2024(prepared):
    juntos = prepared[prepared["ano"] == 2023].merge(prepared[prepared["ano"] == 2024], on="ra")
    iguais = (juntos["data_nascimento_x"] == juntos["data_nascimento_y"]).mean()
    assert iguais > 0.98


def test_idade_coerente_com_o_nascimento(prepared):
    diferenca = prepared["ano"] - prepared["ano_nascimento"] - prepared["idade"]
    assert diferenca.isin([0, 1]).all()


def test_nenhuma_linha_vai_para_a_quarentena(prepared):
    ajustada, _ = qualidade.ajustar_escala(prepared)
    aprovadas, quarentena, _ = qualidade.checar(ajustada)
    assert quarentena.empty and len(aprovadas) == len(prepared)


def test_avisos_conhecidos_da_base(prepared):
    ajustada, _ = qualidade.ajustar_escala(prepared)
    _, _, registros = qualidade.checar(ajustada)
    avisos = {(r["checagem"], r["ano"]): r["linhas"] for r in registros if r["tipo"] == "aviso" and r["linhas"]}
    assert avisos == {
        ("pedra_diferente_do_corte_de_quartzo", 2025): 1,
        ("defasagem_diferente_de_fase_menos_ideal", 2024): 2,
        ("defasagem_diferente_de_fase_menos_ideal", 2025): 35,
        ("possivel_aluno_repetido", 2025): 2,
    }


def test_aluno_repetido_em_2025(prepared):
    _, _, registros = qualidade.checar(prepared)
    assert {r["ano"]: r["linhas"] for r in registros if r["checagem"] == "possivel_aluno_repetido" and r["linhas"]} == {2025: 2}
    repetidos = prepared[prepared["ra"].isin(["RA-325", "RA-536"]) & (prepared["ano"] == 2025)]
    assert sorted(repetidos["fase"].tolist()) == [2, 3]
    assert repetidos.drop(columns=["ra", "fase", "fase_ideal", "defasagem", "_linha"]).drop_duplicates().shape[0] == 1


def test_inde_bate_com_a_formula_onde_da_para_conferir(prepared):
    ajustada, _ = qualidade.ajustar_escala(prepared)
    _, _, registros = qualidade.checar(ajustada)
    conferidas = {r["ano"]: r["linhas"] for r in registros if r["checagem"] == "inde_conferido_pela_formula"}
    # 2022 não tem IPP; nos outros anos, todas as linhas com INDE, inclusive as 30 da Casa Mágica em 2025
    assert conferidas == {2022: 0, 2023: 931, 2024: 1054, 2025: 1062}
    diferenca = (ajustada["inde"] - qualidade.inde_pela_formula(ajustada)).abs()
    assert diferenca.max() < 0.015


def test_quartzo_e_inde_abaixo_de_6(prepared):
    com_inde = prepared.dropna(subset=["inde", "pedra"])
    diferentes = com_inde[(com_inde["pedra"] == "Quartzo") != (com_inde["inde"] < config.CORTE_QUARTZO)]
    # Único caso: INDE exatamente 6,0 classificado como Quartzo na aba de 2025
    assert diferentes[["ano", "inde"]].values.tolist() == [[2025, 6.0]]
