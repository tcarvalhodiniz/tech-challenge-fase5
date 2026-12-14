import numpy as np
import pandas as pd
import pytest

from src import analise


def test_intervalo_wilson():
    assert analise.intervalo_wilson(10, 100) == pytest.approx((0.0552, 0.1744), abs=1e-4)
    assert analise.intervalo_wilson(0, 20)[0] == 0.0
    assert np.isnan(analise.intervalo_wilson(0, 0)).all()


def test_ajuste_de_holm():
    assert analise.ajuste_holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert analise.ajuste_holm([0.6, 0.7]).max() == 1.0


def test_taxa_por_grupo():
    tabela = analise.taxa_por_grupo(pd.DataFrame({"g": ["a", "a", "b", "b"], "alvo": [1, 0, 0, 0]}), "g").set_index("g")
    assert tabela.loc["a", ["alunos", "casos", "taxa"]].tolist() == [2, 1, 0.5]
    assert tabela.loc["a", "ic_inferior"] < 0.5 < tabela.loc["a", "ic_superior"]


def test_psi_ignora_diferenca_de_casas_decimais():
    notas = np.repeat([5.6, 6.3, 7.5, 8.8], 50)
    assert analise.psi(notas, notas + 0.01) == pytest.approx(0)
    assert analise.psi(notas, notas - 3) > 0.25


def test_auc_do_indicador_que_separa_e_do_que_nao_separa():
    pares = pd.DataFrame({"ano": 2022, "alvo": [1] * 20 + [0] * 80, "bom": np.arange(100.0), "constante": 5.0})
    tabela = analise.separacao_dos_indicadores(pares, ["bom", "constante"]).set_index("indicador")
    assert tabela.loc["bom", "auc"] == pytest.approx(1.0)
    assert tabela.loc["constante", "auc"] == pytest.approx(0.5)


def test_perfis_separam_quem_tem_indicadores_baixos():
    sorteio = np.random.default_rng(0)
    centros = {"baixo": (4, 4), "atrasado": (8, 2.5), "adequado": (8, 10)}
    partes = []
    for nome, (nivel, ian) in centros.items():
        grupo = pd.DataFrame({c: sorteio.normal(nivel, 0.3, 40) for c in ("ida", "ieg", "ipv", "iaa", "ips")})
        partes.append(grupo.assign(ian=ian, ano=2022, alvo=int(nome == "baixo"), esperado=nome))
    dados = pd.concat(partes, ignore_index=True)
    perfil = analise.perfis_de_alunos(dados)

    cruzado = pd.crosstab(dados["esperado"], perfil)
    assert cruzado.loc["baixo", analise.PERFIL_BAIXO] == 40
    assert cruzado.loc["atrasado", analise.PERFIL_ATRASADO] == 40
    assert cruzado.loc["adequado", analise.PERFIL_ADEQUADO] == 40
    assert analise.resumo_dos_perfis(dados, perfil).loc[analise.PERFIL_BAIXO, "parte_dos_casos"] == 1.0
