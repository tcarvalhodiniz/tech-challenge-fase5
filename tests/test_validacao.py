import numpy as np
import pandas as pd
import pytest

from src import validacao


@pytest.fixture
def treino():
    """Cem alunos; metade tem par em 2022 e em 2023."""
    em_2022 = [{"id_aluno": f"A-{i}", "ano": 2022, "alvo": int(i % 5 == 0)} for i in range(75)]
    em_2023 = [{"id_aluno": f"A-{i}", "ano": 2023, "alvo": int(i % 4 == 0)} for i in range(25, 100)]
    return pd.DataFrame(em_2022 + em_2023)


def test_temporal_treina_no_ano_anterior_e_valida_no_seguinte(treino):
    antes, depois = validacao.temporal(treino)
    assert treino["ano"].iloc[antes].unique().tolist() == [2022]
    assert treino["ano"].iloc[depois].unique().tolist() == [2023]


def test_por_aluno_nao_repete_aluno_entre_treino_e_validacao(treino):
    validados = []
    for antes, depois in validacao.por_aluno(treino):
        assert not set(treino["id_aluno"].iloc[antes]) & set(treino["id_aluno"].iloc[depois])
        assert treino["alvo"].iloc[depois].sum() > 0
        validados += depois.tolist()
    assert sorted(validados) == list(np.arange(len(treino)))


def test_par_de_teste_nao_entra_na_escolha_do_modelo(treino):
    com_teste = pd.concat([treino, pd.DataFrame([{"id_aluno": "A-1", "ano": 2024, "alvo": 0}])], ignore_index=True)
    with pytest.raises(ValueError):
        validacao.temporal(com_teste)
    with pytest.raises(ValueError):
        list(validacao.por_aluno(com_teste))
