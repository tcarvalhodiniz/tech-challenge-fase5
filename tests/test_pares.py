from datetime import date

import pandas as pd
import pytest

from src import config, pares, preparacao


def _prepared(*linhas):
    """Prepared mínima: cada linha precisa de ano e ra, e o resto tem valor padrão."""
    padrao = {
        "genero": "F", "ano_nascimento": 2012, "data_nascimento": date(2012, 5, 1), "idade": 11, "ano_ingresso": 2021,
        "tipo_escola": "publica", "fase": 2, "fase_ideal": 3, "defasagem": -1, "n_avaliacoes": 3,
        "iaa": 8.0, "ieg": 8.0, "ips": 7.5, "ipp": 7.5, "ida": 6.0, "ipv": 7.0, "ian": 5.0,
        "nota_mat": 6.0, "nota_por": 6.0, "nota_ing": None, "inde": 7.1, "pedra": "Ametista",
        "inde_ano_anterior": None, "pedra_ano_anterior": None,
    }
    tabela = pd.DataFrame([{**padrao, **linha, "_linha": i} for i, linha in enumerate(linhas, start=2)])
    tabela["escala_fase"] = tabela["ano"].map(lambda ano: "desde_2025" if ano >= 2025 else "ate_2024")
    tabela["inde_ano_anterior"] = tabela["inde_ano_anterior"].astype("float64")
    return tabela


def _ids(prepared, ano):
    return pares.identificar_alunos(prepared)[prepared["ano"] == ano].tolist()


def test_ate_2024_o_id_vem_do_ra():
    prepared = _prepared({"ano": 2022, "ra": "RA-7"}, {"ano": 2023, "ra": "RA-7"}, {"ano": 2024, "ra": "RA-9"})
    assert pares.identificar_alunos(prepared).tolist() == ["A-7", "A-7", "A-9"]


def test_aluno_de_2025_recebe_o_id_que_tinha_em_2024():
    prepared = _prepared(
        {"ano": 2024, "ra": "RA-10", "inde": 7.1234},
        {"ano": 2025, "ra": "RA-3", "inde_ano_anterior": 7.12341},
        {"ano": 2025, "ra": "RA-10", "data_nascimento": date(2014, 1, 9)},
    )
    # O RA-10 de 2025 é outro aluno: a numeração recomeçou
    assert _ids(prepared, 2025) == ["A-10", "B-10"]


def test_mesmo_nascimento_e_genero_desempata_pelo_inde():
    prepared = _prepared(
        {"ano": 2024, "ra": "RA-1", "inde": 7.1}, {"ano": 2024, "ra": "RA-2", "inde": 6.4},
        {"ano": 2025, "ra": "RA-50", "inde_ano_anterior": 6.4}, {"ano": 2025, "ra": "RA-51", "inde_ano_anterior": 7.1},
    )
    assert _ids(prepared, 2025) == ["A-2", "A-1"]


def test_ligacao_com_duas_respostas_possiveis_fica_em_aberto():
    prepared = _prepared(
        {"ano": 2024, "ra": "RA-1", "inde": 7.1}, {"ano": 2024, "ra": "RA-2", "inde": 7.1},
        {"ano": 2025, "ra": "RA-50", "inde_ano_anterior": 7.1},
    )
    assert _ids(prepared, 2025) == ["B-50"]


def test_par_junta_a_origem_com_o_alvo_do_ano_seguinte():
    prepared = _prepared(
        {"ano": 2022, "ra": "RA-1", "ida": 4.0, "inde": 6.2, "pedra": "Ágata"},
        {"ano": 2023, "ra": "RA-1", "ida": 9.0, "inde": 5.5, "pedra": "Quartzo", "inde_ano_anterior": 6.2},
    )
    tabela, _ = pares.montar_pares(prepared)
    par = tabela.iloc[0]

    assert len(tabela) == 1
    assert (par["ano"], par["ano_destino"], par["conjunto"]) == (2022, 2023, "treino")
    assert (par["ida"], par["inde"], par["pedra"]) == (4.0, 6.2, "Ágata")
    assert (par["inde_destino"], par["pedra_destino"], par["alvo"]) == (5.5, "Quartzo", 1)
    assert set(pares.conferir(tabela, prepared).values()) == {0}


def test_alvo_segue_a_pedra_publicada_e_nao_o_corte_do_inde():
    prepared = _prepared(
        {"ano": 2024, "ra": "RA-1", "inde": 7.1},
        {"ano": 2025, "ra": "RA-8", "inde": 6.0, "pedra": "Quartzo", "inde_ano_anterior": 7.1},
    )
    tabela, _ = pares.montar_pares(prepared)
    assert tabela["alvo"].tolist() == [1] and tabela["conjunto"].tolist() == ["teste"]


def test_quem_fica_fora_da_populacao_aparece_no_funil():
    outro_dia = date(2011, 3, 3)
    prepared = _prepared(
        {"ano": 2024, "ra": "RA-1", "inde": None, "pedra": None, "fase": 8},  # universitário, sem INDE
        {"ano": 2024, "ra": "RA-2", "inde": 6.9},  # não está na aba de 2025
        {"ano": 2024, "ra": "RA-3", "inde": 8.2, "data_nascimento": outro_dia},  # vai para a Casa Mágica
        {"ano": 2024, "ra": "RA-4", "inde": 7.7},  # par válido
        {"ano": 2025, "ra": "RA-1", "inde_ano_anterior": 8.2, "data_nascimento": outro_dia, "fase": preparacao.FASE_CASA_MAGICA},
        {"ano": 2025, "ra": "RA-2", "inde_ano_anterior": 7.7},
    )
    tabela, funil = pares.montar_pares(prepared)
    assert tabela["id_aluno"].tolist() == ["A-4"]
    assert funil[funil["ano"] == 2024]["alunos"].tolist() == [4, 3, 2, 2, 1, 0]


def test_casa_magica_fica_fora_tambem_na_inferencia():
    prepared = _prepared(
        {"ano": 2025, "ra": "RA-1", "fase": 5}, {"ano": 2025, "ra": "RA-2", "fase": preparacao.FASE_CASA_MAGICA},
        {"ano": 2025, "ra": "RA-3", "inde": None},
    )
    assert pares.populacao(prepared).tolist() == [True, False, False]


@pytest.mark.parametrize("pedra_da_segunda_linha, pares_esperados", [("Topázio", 1), ("Ametista", 0)])
def test_aluno_com_duas_linhas_no_ano_seguinte(pedra_da_segunda_linha, pares_esperados):
    prepared = _prepared(
        {"ano": 2024, "ra": "RA-985", "inde": 8.5, "pedra": "Topázio"},
        {"ano": 2025, "ra": "RA-325", "inde_ano_anterior": 8.5, "pedra": "Topázio"},
        {"ano": 2025, "ra": "RA-536", "inde_ano_anterior": 8.5, "pedra": pedra_da_segunda_linha},
    )
    tabela, _ = pares.montar_pares(prepared)
    assert _ids(prepared, 2025) == ["A-985", "A-985"]
    assert len(tabela) == pares_esperados


def test_par_nao_leva_ra_nem_data_de_nascimento():
    assert not {"ra", "data_nascimento", "ano_nascimento"} & set(pares.NOMES)


def test_conferencia_acusa_par_errado():
    prepared = _prepared(
        {"ano": 2022, "ra": "RA-1", "inde": 6.2}, {"ano": 2023, "ra": "RA-1", "pedra": "Quartzo", "inde_ano_anterior": 6.2},
    )
    tabela, _ = pares.montar_pares(prepared)
    tabela["alvo"], tabela["inde"] = 0, 6.9
    problemas = pares.conferir(tabela, prepared)
    assert problemas["alvo diferente da pedra do ano seguinte"] == 1
    assert problemas["INDE da origem diferente do registrado na aba seguinte"] == 1


def test_anos_de_treino_e_teste_nao_se_misturam():
    assert config.ANO_TESTE not in config.ANOS_TREINO
    assert [pares.conjunto_do_ano(ano) for ano in (2022, 2023, 2024)] == ["treino", "treino", "teste"]
