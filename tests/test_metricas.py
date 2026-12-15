import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src import metricas


def test_lista_pega_os_de_maior_risco():
    assert metricas.na_lista([0.1, 0.9, 0.3, 0.8, 0.2], 0.4).tolist() == [False, True, False, True, False]


def test_lista_arredonda_as_vagas_para_cima():
    assert metricas.na_lista([0.5] * 11, 0.2).sum() == 3
    assert metricas.na_lista([0.5] * 35, 0.2).sum() == 7


def test_desempenho_da_selecao():
    resultado = metricas.desempenho_da_selecao([1, 1, 0, 0], [True, False, True, False])
    assert resultado == {"selecionados": 2, "acertos": 1, "recall": 0.5, "precisao": 0.5}


def test_desempenho_da_ordenacao_perfeita():
    resultado = metricas.desempenho_da_ordenacao([0, 0, 0, 0, 1], [0.1, 0.2, 0.3, 0.4, 0.9], 0.2)
    assert resultado["pr_auc"] == resultado["roc_auc"] == resultado["recall_na_lista"] == pytest.approx(1.0)
    assert resultado["taxa"] == pytest.approx(0.2)


def test_regra_simples_poe_o_menor_inde_na_frente():
    risco = metricas.risco_da_regra_simples(pd.DataFrame({"inde": [7.5, 4.9, 8.8]}))
    assert metricas.na_lista(risco, 0.3).tolist() == [False, True, False]


def test_pr_auc_com_pesos_da_o_mesmo_que_o_scikit_learn():
    sorteio = np.random.default_rng(1)
    alvo = sorteio.integers(0, 2, 60)
    risco = sorteio.integers(0, 12, 60) / 10  # com muitos empates
    pesos = sorteio.integers(0, 4, (5, 60)).astype(float)
    esperado = [average_precision_score(alvo, risco, sample_weight=p) for p in pesos]
    assert metricas.pr_auc_com_pesos(alvo, risco, pesos) == pytest.approx(esperado)


def test_amostra_sem_casos_fica_sem_pr_auc():
    pesos = np.array([[1, 1, 1], [0, 2, 1]])
    assert np.isnan(metricas.pr_auc_com_pesos([1, 0, 0], [0.9, 0.5, 0.1], pesos)).tolist() == [False, True]


def test_brier():
    assert metricas.brier([1, 0], [1.0, 0.0]) == 0
    assert metricas.brier([1, 0, 0, 0], [0.25] * 4) == pytest.approx(0.1875)


def test_acertar_o_ano_nao_conta_como_acerto():
    ano = np.repeat([2022, 2023], 100)
    alvo = np.r_[np.tile([1] + [0] * 9, 10), np.tile([1] * 5 + [0] * 5, 10)]  # 10% e 50% de casos
    so_o_ano = (ano == 2023).astype(float)
    assert metricas.desempenho_da_ordenacao(alvo, so_o_ano)["roc_auc"] > 0.7
    assert metricas.desempenho_dentro_do_ano(alvo, so_o_ano, ano)["roc_auc"] == pytest.approx(0.5)
