import numpy as np
import pandas as pd
import pytest

from src import avaliacao
from tests.exemplos import pares_de_exemplo


@pytest.fixture
def treino():
    return pares_de_exemplo()


class _Espiao:
    """Modelo falso que anota quem treinou e quem foi avaliado, e usa o IDA baixo como risco."""

    vistos: list = []

    def fit(self, X, y):
        self.treinou = set(X.index)
        return self

    def predict_proba(self, X):
        _Espiao.vistos.append((self.treinou, set(X.index)))
        return np.column_stack([X["ida"] / 10, 1 - X["ida"] / 10])


def test_modelo_nunca_e_avaliado_com_aluno_que_viu(treino):
    _Espiao.vistos = []
    resultado = avaliacao.medir(avaliacao.prever(_Espiao, treino[["ida"]], treino, repeticoes=2), treino)
    por_aluno, temporal = _Espiao.vistos[:-1], _Espiao.vistos[-1]
    assert len(por_aluno) == 2 * 5
    for treinou, avaliou in por_aluno:
        assert not set(treino["id_aluno"].iloc[list(treinou)]) & set(treino["id_aluno"].iloc[list(avaliou)])
    assert treino["ano"].iloc[list(temporal[0])].unique().tolist() == [2022]
    assert treino["ano"].iloc[list(temporal[1])].unique().tolist() == [2023]
    # O alvo do exemplo é quem tem IDA baixo, então a ordem é quase perfeita
    assert resultado["pr_auc_por_aluno"] > 0.95 and resultado["pr_auc_ano_seguinte"] > 0.95


def test_regra_simples_passa_pelas_mesmas_medidas(treino):
    com_inde = treino.assign(inde=treino["ida"])
    da_regra = avaliacao.medir(avaliacao.prever_com_a_regra_simples(com_inde), com_inde)
    do_modelo = avaliacao.medir(avaliacao.prever(_Espiao, treino[["ida"]], treino, repeticoes=1), treino)
    # O modelo falso e a regra ordenam pelo mesmo valor
    assert da_regra == do_modelo


def test_reamostra_leva_os_dois_pares_do_aluno_juntos(treino):
    pesos = avaliacao.sortear_alunos(treino, reamostras=20)
    assert pesos.shape == (20, len(treino))
    por_aluno = pd.DataFrame(pesos.T).groupby(treino["id_aluno"].to_numpy())
    assert (por_aluno.nunique() == 1).all().all()
    assert (por_aluno.first().sum() == treino["id_aluno"].nunique()).all()


def test_reamostra_em_que_todos_aparecem_uma_vez_repete_a_medida(treino):
    previsoes = avaliacao.prever_com_a_regra_simples(treino)
    da_reamostra = avaliacao.pr_auc_nas_reamostras(previsoes, treino, np.ones((1, len(treino))))
    medida = avaliacao.medir(previsoes, treino)
    for nome, valor in da_reamostra.items():
        assert valor[0] == pytest.approx(medida[nome])
