import pandas as pd
import pytest

from src import features, treino
from tests.exemplos import pares_de_exemplo


def _modelos(**candidatos):
    """Tabela de comparação mínima. Cada candidato traz o ganho sobre a regra e o limite da distância para o melhor."""
    linhas = [{"modelo": treino.REGRA, "papel": "baseline", "ganho_por_aluno": 0.0, "ganho_ano_seguinte": 0.0,
               "distancia_por_aluno_ate": 0.0, "distancia_ano_seguinte_ate": 0.0}]
    for nome, (ganhos, limites) in candidatos.items():
        linhas.append({"modelo": nome, "papel": "candidato", "ganho_por_aluno": ganhos[0], "ganho_ano_seguinte": ganhos[1],
                       "distancia_por_aluno_ate": limites[0], "distancia_ano_seguinte_ate": limites[1]})
    return pd.DataFrame(linhas)


def test_no_empate_fica_o_modelo_mais_simples():
    assert treino.escolher(_modelos(simples=((0.05, 0.05), (0.01, 0.02)), complexo=((0.07, 0.08), (0.0, 0.0)))) == "simples"


def test_modelo_pior_fora_da_margem_de_erro_nao_e_escolhido():
    # O simples empata em uma validação e perde na outra
    assert treino.escolher(_modelos(simples=((0.05, 0.02), (0.01, -0.01)), complexo=((0.07, 0.08), (0.0, 0.0)))) == "complexo"


def test_modelo_que_perde_da_regra_simples_nao_e_escolhido():
    assert treino.escolher(_modelos(simples=((0.05, -0.01), (0.01, 0.01)), complexo=((0.07, 0.08), (0.0, 0.0)))) == "complexo"
    with pytest.raises(RuntimeError, match="regra simples"):
        treino.escolher(_modelos(simples=((0.05, -0.01), (0.0, 0.0))))


def test_candidatos_vao_do_mais_simples_ao_mais_complexo():
    nomes = [c.nome for c in treino.CANDIDATOS]
    assert nomes[0] == "regressao_logistica" and nomes[-1] == "rede_neural"
    assert {treino.TAXA, treino.REGRA, *nomes} == set(treino.TITULOS)


@pytest.fixture(scope="module")
def exemplo():
    pares = pares_de_exemplo()
    return features.para_o_modelo(pares, features.medias_do_ano(pares)), pares


@pytest.fixture(scope="module")
def comparacao(exemplo):
    logistica, do_inde, *_ = treino.CANDIDATOS
    enxutos = [
        treino.Candidato(logistica.nome, logistica.titulo, logistica.criar, {"C": [0.001, 1.0], "class_weight": [None]}),
        treino.Candidato(do_inde.nome, do_inde.titulo, do_inde.criar, {"alpha": [1.0]}, do_inde.aprende),
    ]
    return treino.comparar(*exemplo, enxutos, repeticoes=1)


def test_comparacao_tem_os_baselines_e_os_candidatos(comparacao):
    tabela = comparacao.modelos.set_index("modelo")
    assert tabela["papel"].to_dict() == {
        treino.TAXA: "baseline", treino.REGRA: "baseline", "regressao_logistica": "candidato", "regressao_do_inde": "candidato",
    }
    # A taxa do treino não ordena ninguém, e a regra simples não dá uma probabilidade
    assert tabela.loc[treino.TAXA, ["recall_por_aluno", "roc_auc_por_aluno"]].isna().all()
    assert tabela.loc[treino.REGRA, ["brier_por_aluno", "brier_ano_seguinte"]].isna().all()
    assert (tabela.loc[treino.REGRA, ["ganho_por_aluno", "ganho_ano_seguinte"]] == 0).all()
    # O alvo do exemplo depende só do IDA, e o INDE do exemplo não diz nada sobre ele
    assert (tabela.loc["regressao_logistica", ["ganho_por_aluno_de", "ganho_ano_seguinte_de"]] > 0).all()


def test_cada_candidato_fica_com_a_melhor_combinacao(comparacao):
    da_logistica = comparacao.busca[comparacao.busca["modelo"] == "regressao_logistica"]
    assert len(da_logistica) == 2
    melhor = da_logistica.loc[da_logistica["media_pr_auc"].idxmax()]
    assert melhor["parametros"] == str(comparacao.parametros["regressao_logistica"])
    assert comparacao.modelos.set_index("modelo").loc["regressao_logistica", "media_pr_auc"] == melhor["media_pr_auc"]


def test_intervalo_contem_a_medida(comparacao):
    for divisao in treino.DIVISOES:
        medida = comparacao.modelos[f"pr_auc_{divisao}"]
        assert (comparacao.modelos[f"pr_auc_{divisao}_de"] <= medida).all() and (medida <= comparacao.modelos[f"pr_auc_{divisao}_ate"]).all()


@pytest.mark.parametrize("candidato", treino.CANDIDATOS, ids=lambda c: c.nome)
def test_todo_candidato_treina_e_separa_o_exemplo(candidato, exemplo):
    X, pares = exemplo
    estimador = treino.treinar(candidato.nome, candidato.combinacoes()[0], X, pares)
    risco = estimador.predict_proba(X)[:, 1]
    assert risco[pares["alvo"] == 1].mean() > 2 * risco[pares["alvo"] == 0].mean()
