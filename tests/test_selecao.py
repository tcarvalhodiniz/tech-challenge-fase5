import numpy as np
import pandas as pd
import pytest

from src import selecao
from src.features import FEATURES
from tests.exemplos import pares_de_exemplo


@pytest.fixture
def treino():
    return pares_de_exemplo()


def test_coluna_que_entrega_o_ano_e_percebida(treino):
    em_outra_escala = treino["ida"] + 10 * (treino["ano"] == 2023)
    assert selecao.auc_do_ano(em_outra_escala, treino) > 0.95
    assert selecao.auc_do_ano(treino["ida"], treino) < 0.75


def test_colunas_testadas_vem_so_do_ano_de_origem(treino):
    X = selecao.candidatas(treino.assign(iaa=[0.0] + [8.0] * (len(treino) - 1)))
    assert {coluna for colunas in selecao.CONJUNTOS.values() for coluna in colunas} <= set(X.columns)
    assert not [c for c in X.columns if "destino" in c or c == "alvo"]
    # IAA zero é de quem não respondeu
    assert X["iaa_respondido"].isna().tolist() == [True] + [False] * (len(treino) - 1)
    assert X["iaa_sem_resposta"].sum() == 1


def test_conferencia_acusa_feature_que_entrega_o_alvo_ou_o_ano():
    sinais = pd.DataFrame({
        "coluna": ["ida", "ips", "ipv"], "no_modelo": [True, False, True],
        "auc_do_alvo": [0.99, 0.6, 0.7], "auc_do_ano": [0.5, 0.97, 0.96],
    })
    # O IPS passa do limite, mas não está no modelo
    assert list(selecao.conferir(sinais).values()) == [1, 1]


def test_comparacao_poe_a_regra_simples_na_primeira_linha(treino):
    tabela = selecao.comparar(treino, {selecao.ESCOLHIDO: FEATURES}, repeticoes=1).set_index("conjunto")
    assert tabela.index.tolist() == [selecao.REGRA_SIMPLES, selecao.ESCOLHIDO]
    assert tabela["colunas"].tolist() == [0, 4] and tabela.notna().all().all()
    assert (tabela.loc[selecao.ESCOLHIDO, [c for c in tabela.columns if c.startswith("dif_")]] == 0).all()


def test_comparacao_nao_muda_com_a_ordem_das_linhas(treino):
    conjunto = {selecao.ESCOLHIDO: FEATURES}
    direto = selecao.comparar(treino, conjunto, repeticoes=1)
    embaralhado = selecao.comparar(treino.sample(frac=1, random_state=1).reset_index(drop=True), conjunto, repeticoes=1)
    medidas = ["pr_auc_por_aluno", "pr_auc_ano_seguinte"]
    assert np.allclose(direto[medidas], embaralhado[medidas], atol=1e-3)
