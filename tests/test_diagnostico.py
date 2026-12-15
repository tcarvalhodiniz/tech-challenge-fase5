import numpy as np
import pandas as pd
import pytest

from src import avaliacao, diagnostico, features, treino
from tests.exemplos import pares_de_exemplo


@pytest.fixture(scope="module")
def pares():
    return pares_de_exemplo()


@pytest.fixture(scope="module")
def risco(pares):
    return 1 / (1 + pares["ida"].to_numpy())


def test_risco_e_a_media_dos_sorteios():
    previsoes = avaliacao.Previsoes(np.array([[0.1, 0.4], [0.3, 0.6]]), np.array([np.nan, 0.5]))
    assert diagnostico.risco_fora_do_treino(previsoes) == pytest.approx([0.2, 0.5])


def test_ha_uma_lista_por_ano(pares):
    # Mesmo com todos os riscos de 2023 acima dos de 2022, os dois anos têm lista
    risco = pares["ano"].to_numpy() + pares["ida"].to_numpy() / 100
    na_lista = pd.Series(diagnostico.lista(pares, risco, 0.2)).groupby(pares["ano"]).sum()
    assert na_lista.to_dict() == {2022: 15, 2023: 15}


def test_lista_maior_pega_mais_casos_e_traz_mais_conversas(pares, risco):
    tabela = diagnostico.tamanhos_da_lista(pares, risco)
    assert (tabela["casos_na_lista"] + tabela["casos_fora"] == pares["alvo"].sum()).all()
    assert (tabela["casos_na_lista"] + tabela["conversas_a_mais"] == tabela["alunos"]).all()
    assert tabela["recall"].is_monotonic_increasing and tabela["conversas_a_mais"].is_monotonic_increasing
    # O risco do exemplo ordena pelo IDA, que define o alvo; a regra simples usa o INDE, que não diz nada
    assert (tabela["recall"] > tabela["recall_da_regra"]).all()


def test_calibracao_compara_previsto_e_observado(pares):
    certo = np.where(pares["alvo"] == 1, 0.9, 0.1)
    tabela = diagnostico.calibracao(pares, certo)
    assert tabela["alunos"].sum() == len(pares) and tabela["casos"].sum() == pares["alvo"].sum()
    assert tabela["previsto"].is_monotonic_increasing
    assert tabela.iloc[-1][["previsto", "observado"]].tolist() == pytest.approx([0.9, 1.0])
    assert (tabela["observado_de"] <= tabela["observado"]).all() and (tabela["observado"] <= tabela["observado_ate"]).all()


def test_faixas_somam_todos_os_alunos(pares, risco):
    tabela = diagnostico.por_faixa(pares, risco)
    assert tabela["alunos"].sum() == len(pares)
    assert tabela["faixa"].tolist() == ["médio", "alto"]  # no exemplo ninguém tem risco abaixo de 5%


def test_recall_por_grupo_usa_a_mesma_lista(pares, risco):
    tabela = diagnostico.por_grupo(pares, risco)
    na_lista = diagnostico.lista(pares, risco) & (pares["alvo"] == 1)
    for grupo in diagnostico.GRUPOS:
        do_grupo = tabela[tabela["grupo"] == grupo]
        assert do_grupo["alunos"].sum() == len(pares) and do_grupo["casos_na_lista"].sum() == na_lista.sum()
    meninas = tabela[tabela["valor"] == "Meninas"].iloc[0]
    casos = (pares["genero"] == "F") & (pares["alvo"] == 1)
    assert meninas["recall"] == pytest.approx((na_lista & casos).sum() / casos.sum())


def test_perfil_dos_erros_separa_quem_ficou_de_fora(pares, risco):
    tabela = diagnostico.perfil_dos_erros(pares, risco).set_index("situacao")
    assert tabela["alunos"].sum() == len(pares)
    assert tabela.loc["Caso na lista", "risco"] > tabela.loc["Fora da lista, sem chegar a Quartzo", "risco"]


def test_peso_das_features_vem_com_o_sentido_da_mudanca(pares):
    X = features.para_o_modelo(pares, features.medias_do_ano(pares))
    tabela = diagnostico.pesos_das_features(lambda: treino.CANDIDATOS[0].criar(C=1.0, class_weight=None), X, pares, reamostras=50).set_index("feature")
    assert tabela.index.tolist() == features.FEATURES
    # No exemplo só o IDA importa: perder 1 ponto aumenta a chance, e o intervalo fica todo acima de 1
    assert tabela.loc["ida", "de"] > 1
    assert (tabela["de"] <= tabela["razao_de_chances"]).all() and (tabela["razao_de_chances"] <= tabela["ate"]).all()


def test_graficos_do_treino(pares, risco):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src import graficos_treino

    X = features.para_o_modelo(pares, features.medias_do_ano(pares))
    enxutos = [treino.Candidato(c.nome, c.titulo, c.criar, {k: v[:1] for k, v in c.grade.items()}, c.aprende) for c in treino.CANDIDATOS[:2]]
    modelos = treino.comparar(X, pares, enxutos, repeticoes=1).modelos
    pesos = diagnostico.pesos_das_features(lambda: enxutos[0].criar(C=1.0, class_weight=None), X, pares, reamostras=20)
    figuras = [
        graficos_treino.ganho_sobre_a_regra(modelos, enxutos[0].nome),
        graficos_treino.tamanho_da_lista(diagnostico.tamanhos_da_lista(pares, risco)),
        graficos_treino.calibracao(diagnostico.calibracao(pares, risco)),
        graficos_treino.peso_das_features(pesos),
    ]
    titulos = [figura.texts[0].get_text() for figura in figuras]
    assert "Regressão logística" in titulos[0] and "20%" in titulos[1]
    plt.close("all")


def test_lista_por_grupo_da_a_mesma_parte_da_lista_para_meninas_e_meninos(pares):
    # Com o risco dos meninos sempre maior, a lista única não chama nenhuma menina
    menino = (pares["genero"] == "M").to_numpy()
    risco = menino + 1 / (2 + pares["ida"].to_numpy())
    tabela = diagnostico.listas_por_genero(pares, risco).set_index("grupo")
    assert tabela.loc["Meninas", ["parte_na_lista_unica", "recall_lista_unica"]].tolist() == [0, 0]
    assert tabela.loc["Meninas", "recall_lista_por_grupo"] > 0.5 and tabela.loc["Meninos", "recall_lista_por_grupo"] > 0.5
    for coluna in ("alunos", "casos"):
        assert tabela.loc["Todos", coluna] == tabela.loc[["Meninas", "Meninos"], coluna].sum()


def test_recall_por_genero_e_o_mesmo_da_tabela_de_grupos(pares, risco):
    grupos = diagnostico.por_grupo(pares, risco).query("grupo == 'Gênero'").set_index("valor")["recall"]
    assert diagnostico.listas_por_genero(pares, risco).set_index("grupo").loc[grupos.index, "recall_lista_unica"].tolist() == pytest.approx(grupos.tolist())
