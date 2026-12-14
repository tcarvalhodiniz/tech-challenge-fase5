import pandas as pd
import pytest

from src import features, pares
from tests.exemplos import prepared_de_exemplo


def _alunos(*linhas):
    padrao = {"ano": 2024, "idade": 11, "fase": 2, "ida": 6.0, "ieg": 8.0, "ipv": 7.0}
    return pd.DataFrame([{**padrao, **linha} for linha in linhas])


@pytest.mark.parametrize("ano, idade, fase, atraso", [
    (2022, 9, 1, 0),
    (2023, 8, 0, 0.5),  # a Alfa cobre 7 e 8 anos
    (2024, 13, 2, 2.5),
    (2024, 7, 1, -2),
    (2025, 12, 5, 0),  # exemplo do documento da PEDE 2025: 12 anos, 7º ano, fase 5
    (2025, 13, 3, 3),
])
def test_anos_de_atraso(ano, idade, fase, atraso):
    assert features.montar(_alunos({"ano": ano, "idade": idade, "fase": fase}))["anos_atraso"].tolist() == [atraso]


@pytest.mark.parametrize("fase_ate_2024, fase_desde_2025", [(4, 7), (5, 8), (6, 9), (7, 10)])
def test_mesmo_ano_escolar_da_o_mesmo_atraso_nas_duas_escalas(fase_ate_2024, fase_desde_2025):
    entradas = _alunos({"ano": 2024, "idade": 16, "fase": fase_ate_2024}, {"ano": 2025, "idade": 16, "fase": fase_desde_2025})
    assert features.montar(entradas)["anos_atraso"].nunique() == 1


def test_indicadores_ficam_com_uma_casa():
    saida = features.montar(_alunos({"ida": 6.04, "ieg": 7.96, "ipv": 7.123}))
    assert saida[["ida", "ieg", "ipv"]].values.tolist() == [[6.0, 8.0, 7.1]]


def test_modelo_recebe_so_as_quatro_features():
    com_sobra = _alunos({}).assign(inde=7.0, pedra="Ametista", genero="F", inde_destino=5.0)
    assert features.montar(com_sobra).columns.tolist() == ["ida", "ieg", "ipv", "anos_atraso"]
    assert not {"inde", "pedra", "genero", "tipo_escola", "id_aluno"} & set(features.ENTRADAS + features.FEATURES)


def test_indicadores_entram_como_diferenca_para_a_media_do_ano():
    populacao = _alunos(
        {"ano": 2023, "ida": 6.0, "ieg": 8.0, "ipv": 7.0}, {"ano": 2023, "ida": 8.0, "ieg": 9.0, "ipv": 7.5},
        {"ano": 2024, "ida": 4.0, "ieg": 6.0, "ipv": 5.0}, {"ano": 2024, "ida": 5.0, "ieg": 6.0, "ipv": 6.0},
    )
    medias = features.medias_do_ano(populacao)
    assert medias.loc[2023].tolist() == [7.0, 8.5, 7.2]  # 7,25 fica com uma casa
    X = features.para_o_modelo(_alunos({"ano": 2023, "ida": 7.5}, {"ano": 2024, "ida": 5.0}), medias)
    # 7,5 em 2023 e 5,0 em 2024 estão os dois meio ponto acima da média
    assert X["ida"].tolist() == [0.5, 0.5]
    assert X.columns.tolist() == features.FEATURES
    # O atraso já vem em anos e não muda
    assert X["anos_atraso"].tolist() == [0.5, 0.5]


def test_cada_linha_e_calculada_sem_olhar_as_outras():
    juntos = _alunos({"ida": 2.0}, {"ida": 9.0, "idade": 14}, {"ano": 2025, "fase": 4})
    sozinhos = pd.concat([features.montar(juntos.iloc[[i]]) for i in range(len(juntos))])
    pd.testing.assert_frame_equal(features.montar(juntos), sozinhos)


def test_entrada_certa_nao_tem_problema():
    entradas = _alunos({}, {"ano": 2025, "idade": 17, "fase": 10}, {"ida": 0, "ieg": 10})
    assert features.problemas(entradas).tolist() == ["", "", ""]


@pytest.mark.parametrize("errado, aviso", [
    ({"ida": 11}, "ida precisa ir de 0 a 10"),
    ({"ieg": -0.1}, "ieg precisa ir de 0 a 10"),
    ({"ipv": None}, "ipv está vazio ou não é um número"),
    ({"ida": "sete"}, "ida está vazio ou não é um número"),
    ({"ida": float("inf")}, "ida precisa ir de 0 a 10"),
    ({"fase": 2.5}, "fase precisa ser um número inteiro"),
    ({"fase": 8}, "fase precisa ir de 0 a 7 até 2024"),
    ({"ano": 2025, "fase": 11}, "fase precisa ir de 0 a 10"),
    ({"ano": 2021}, "ano precisa ir de 2022 a 2025"),
    ({"ano": 2026}, "ano precisa ir de 2022 a 2025"),
    ({"idade": 110}, "idade precisa ir de 6 a 25"),
    ({"idade": 7, "fase": 7}, "idade e fase não combinam"),
])
def test_entrada_errada_diz_o_que_corrigir(errado, aviso):
    certo, com_erro = features.problemas(_alunos({}, errado))
    assert certo == "" and com_erro == aviso


def test_varios_erros_na_mesma_linha_aparecem_juntos():
    assert features.problemas(_alunos({"ida": 12, "idade": None})).iloc[0] == (
        "idade está vazio ou não é um número; ida precisa ir de 0 a 10"
    )


def test_falta_de_campo_para_tudo():
    with pytest.raises(ValueError, match="idade, ipv"):
        features.problemas(_alunos({}).drop(columns=["idade", "ipv"]))


@pytest.fixture
def prepared():
    """Três alunos: um nos três anos, um que sai e um que só tem o último ano."""
    return prepared_de_exemplo(
        {"ano": 2022, "ra": "RA-1", "inde": 6.4, "ida": 5.04},
        {"ano": 2023, "ra": "RA-1", "inde": 6.8, "ida": 6.0, "inde_ano_anterior": 6.4},
        {"ano": 2024, "ra": "RA-1", "inde": 5.2, "ida": 3.0, "pedra": "Quartzo", "inde_ano_anterior": 6.8},
        {"ano": 2022, "ra": "RA-2", "inde": 7.7, "ida": 8.0, "ano_nascimento": 2013, "fase": 1},
        {"ano": 2024, "ra": "RA-3", "inde": 7.1, "ida": 7.0, "ano_nascimento": 2011, "fase": 3},
    )


def test_tabela_tem_todos_os_alunos_que_podem_receber_previsao(prepared):
    tabela = features.tabela(prepared)
    assert tabela[["id_aluno", "ano"]].values.tolist() == [["A-1", 2022], ["A-2", 2022], ["A-1", 2023], ["A-1", 2024], ["A-3", 2024]]
    assert tabela.columns.tolist() == features.NOMES
    assert not {"alvo", "inde_destino", "pedra_destino", "ra", "data_nascimento"} & set(tabela.columns)


def test_idade_e_a_que_o_aluno_completa_no_ano():
    # Nasceu em dezembro de 2012: na planilha de 2024 ainda tem 11 anos
    prepared = prepared_de_exemplo({"ano": 2024, "ra": "RA-1", "ano_nascimento": 2012, "idade": 11, "fase": 3})
    linha = features.tabela(prepared).iloc[0]
    assert (linha["idade"], linha["anos_atraso"]) == (12, -0.5)


def test_pares_recebem_as_entradas_da_tabela(prepared):
    juntos = features.juntar_aos_pares(pares.montar_pares(prepared)[0], features.tabela(prepared))
    assert juntos[["ano", "idade", "ida", "anos_atraso", "alvo"]].values.tolist() == [[2022, 10, 5.0, -0.5, 0], [2023, 11, 6.0, 0.5, 1]]
    # O que o modelo calcula com as entradas é igual ao que está na tabela
    pd.testing.assert_frame_equal(features.montar(juntos), juntos[features.FEATURES], check_dtype=False)


def test_ordem_dos_pares_nao_depende_da_ordem_de_leitura(prepared):
    tabela, pares_alvo = features.tabela(prepared), pares.montar_pares(prepared)[0]
    embaralhado = features.juntar_aos_pares(pares_alvo.sample(frac=1, random_state=3), tabela.sample(frac=1, random_state=5))
    pd.testing.assert_frame_equal(embaralhado, features.juntar_aos_pares(pares_alvo, tabela))


def test_aluno_com_duas_linhas_no_ano_entra_uma_vez():
    prepared = prepared_de_exemplo(
        {"ano": 2024, "ra": "RA-985", "inde": 8.5},
        {"ano": 2025, "ra": "RA-325", "inde_ano_anterior": 8.5}, {"ano": 2025, "ra": "RA-536", "inde_ano_anterior": 8.5},
    )
    assert features.tabela(prepared)["id_aluno"].tolist() == ["A-985", "A-985"]
    assert features.tabela(prepared)["ano"].tolist() == [2024, 2025]


def test_conferencia_passa_na_tabela_certa(prepared):
    problemas = features.conferir(features.tabela(prepared), prepared, pares.montar_pares(prepared)[0])
    assert set(problemas.values()) == {0}


def test_conferencia_acusa_coluna_do_ano_seguinte(prepared):
    tabela_de_pares = pares.montar_pares(prepared)[0]
    vazada = features.tabela(prepared).merge(tabela_de_pares[["id_aluno", "ano", "inde_destino"]], how="left")
    assert features.conferir(vazada, prepared, tabela_de_pares)["coluna do ano seguinte na tabela"] == 1


def test_conferencia_acusa_feature_calculada_com_a_base_toda(prepared, monkeypatch):
    original = features.montar
    monkeypatch.setattr(features, "montar", lambda entradas: original(entradas).assign(ida=lambda d: d["ida"] - d["ida"].mean()))
    problemas = features.conferir(features.tabela(prepared), prepared, pares.montar_pares(prepared)[0])
    assert problemas["linha que muda quando o aluno é calculado sozinho"] > 0
    assert problemas["linha que muda quando os anos seguintes são apagados"] > 0


def test_conferencia_acusa_feature_que_olha_o_ano_seguinte(prepared, monkeypatch):
    original = features.tabela

    def com_o_futuro(base):
        certa = original(base)
        seguinte = certa.assign(ano=certa["ano"] - 1)[["id_aluno", "ano", "inde"]].rename(columns={"inde": "proximo"})
        juntas = certa.merge(seguinte, on=["id_aluno", "ano"], how="left")
        return juntas.assign(ieg=juntas["proximo"].fillna(juntas["ieg"])).drop(columns="proximo")

    monkeypatch.setattr(features, "tabela", com_o_futuro)
    problemas = features.conferir(features.tabela(prepared), prepared, pares.montar_pares(prepared)[0])
    assert problemas["linha que muda quando os anos seguintes são apagados"] == 2


def test_conferencia_acusa_par_sem_a_linha_de_origem(prepared):
    tabela = features.tabela(prepared)
    sem_a_origem = tabela[~((tabela["id_aluno"] == "A-1") & (tabela["ano"] == 2023))].reset_index(drop=True)
    assert features.conferir(sem_a_origem, prepared, pares.montar_pares(prepared)[0])["par de treino ou teste sem a linha de origem"] == 1


def test_conferencia_acusa_aluno_repetido(prepared):
    tabela = features.tabela(prepared)
    repetida = pd.concat([tabela, tabela.iloc[[0]]], ignore_index=True)
    assert features.conferir(repetida, prepared, pares.montar_pares(prepared)[0])["aluno repetido no mesmo ano"] == 1
