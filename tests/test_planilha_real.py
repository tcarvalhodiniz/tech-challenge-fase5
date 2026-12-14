"""Testes com a planilha da PEDE. Rodam só se o arquivo estiver em data/ (pasta fora do Git)."""

from pathlib import Path

import pandas as pd
import pytest

from src import analise, config, features, ingestao, pares, preparacao, qualidade, selecao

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


@pytest.fixture(scope="module")
def base(prepared):
    ajustada, _ = qualidade.ajustar_escala(prepared)
    return ajustada


@pytest.fixture(scope="module")
def pares_e_funil(base):
    return pares.montar_pares(base)


def test_todo_aluno_de_2025_com_inde_de_2024_foi_ligado(base):
    ids = pares.identificar_alunos(base)
    de_2025 = base["ano"] == 2025
    com_inde_de_2024 = de_2025 & base["inde_ano_anterior"].notna()
    assert com_inde_de_2024.sum() == 754
    assert ids[com_inde_de_2024].str.startswith("A-").all()
    assert ids[de_2025 & ~com_inde_de_2024].str.startswith("B-").all()
    # O único aluno em duas linhas é o aluno repetido da aba de 2025
    ligados = ids[com_inde_de_2024]
    assert base.loc[ligados[ligados.duplicated(keep=False)].index, "ra"].tolist() == ["RA-325", "RA-536"]


def test_ano_de_ingresso_confirma_a_ligacao_de_2024_a_2025(base):
    com_id = base.assign(id_aluno=pares.identificar_alunos(base))
    juntos = com_id[com_id["ano"] == 2025].merge(com_id[com_id["ano"] == 2024], on="id_aluno")
    assert len(juntos) == 754
    assert (juntos["ano_ingresso_x"] == juntos["ano_ingresso_y"]).sum() == 752


def test_funil_dos_pares(pares_e_funil):
    _, funil = pares_e_funil
    assert funil.groupby("ano")["alunos"].apply(list).to_dict() == {
        2022: [860, 860, 600, 570, 570, 52],
        2023: [1014, 931, 690, 678, 678, 74],
        2024: [1156, 1054, 753, 753, 723, 100],
    }


def test_pares_passam_em_todas_as_conferencias(base, pares_e_funil):
    tabela, _ = pares_e_funil
    assert len(tabela) == 1971 and tabela["alvo"].sum() == 226
    assert set(pares.conferir(tabela, base).values()) == {0}


def test_alunos_do_teste_que_ja_estavam_no_treino(pares_e_funil):
    tabela, _ = pares_e_funil
    treino, teste = tabela[tabela["conjunto"] == "treino"], tabela[tabela["conjunto"] == "teste"]
    assert treino["id_aluno"].nunique() == 814
    assert teste["id_aluno"].isin(treino["id_aluno"]).sum() == 474


def test_populacao_da_inferencia_de_2025(base):
    na_populacao = base[pares.populacao(base) & (base["ano"] == 2025)]
    # São 1.032 linhas e 1.031 alunos, por causa do aluno repetido
    assert len(na_populacao) == 1032
    assert pares.identificar_alunos(base)[na_populacao.index].nunique() == 1031


@pytest.fixture(scope="module")
def tabela_de_features(base):
    return features.tabela(base)


def test_features_passam_em_todas_as_conferencias(base, pares_e_funil, tabela_de_features):
    assert tabela_de_features.groupby("ano").size().to_dict() == {2022: 860, 2023: 931, 2024: 1054, 2025: 1031}
    assert set(features.conferir(tabela_de_features, base, pares_e_funil[0]).values()) == {0}


def test_medias_do_ano_da_planilha(tabela_de_features):
    medias = features.medias_do_ano(tabela_de_features)
    assert medias.columns.tolist() == ["ida", "ieg", "ipv"]
    assert medias.T.to_dict("list") == {2022: [6.1, 7.9, 7.3], 2023: [6.7, 8.7, 8.0], 2024: [6.4, 8.1, 7.4], 2025: [5.9, 8.6, 7.4]}


@pytest.mark.parametrize("ano", [2022, 2023])
def test_idade_esperada_repete_a_fase_ideal_da_planilha(base, ano):
    do_ano = base[pares.populacao(base) & (base["ano"] == ano) & (base["fase_ideal"] <= 7)]
    distancia = do_ano["idade"].astype(float) - features.idade_esperada(do_ano["ano"], do_ano["fase_ideal"])
    assert distancia.abs().max() <= 0.5


def test_so_o_ips_entrega_o_ano_de_origem(pares_e_funil, tabela_de_features):
    tabela, _ = pares_e_funil
    treino = features.juntar_aos_pares(tabela[tabela["conjunto"] == "treino"], tabela_de_features)
    sinais = selecao.sinais_de_vazamento(treino, features.medias_do_ano(tabela_de_features))
    assert set(sinais.loc[sinais["auc_do_ano"] > selecao.LIMITE_DO_ANO, "coluna"]) == {"ips", "ips_posicao"}
    assert set(selecao.conferir(sinais).values()) == {0}


def test_figuras_da_analise(base, pares_e_funil):
    import matplotlib

    matplotlib.use("Agg")
    from src import graficos

    figuras = graficos.todas(base, pares_e_funil[0])
    assert len(figuras) == 7
    graficos.plt.close("all")


def test_transicoes_de_pedra_no_treino(pares_e_funil):
    treino = pares_e_funil[0].query("conjunto == 'treino'")
    assert analise.transicao_de_pedras(treino)["Quartzo"].to_dict() == {"Quartzo": 37, "Ágata": 57, "Ametista": 30, "Topázio": 2}
