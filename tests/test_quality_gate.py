from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src import config, metricas, quality_gate
from tests.exemplos import pares_de_exemplo

CONTRATO_OK = pd.DataFrame({"caso": ["a", "b"], "passou": [True, True]})
TAXA = 0.1


@pytest.fixture(scope="module")
def pares():
    """Um ano só, como no teste de verdade. O alvo é quem tem IDA abaixo de 2."""
    todos = pares_de_exemplo()
    return todos[todos["ano"] == 2023].reset_index(drop=True)


@pytest.fixture(scope="module")
def risco_bom(pares):
    """Ordena pelo IDA, que define o alvo, com chance alta para quem é caso e baixa para os outros."""
    return np.where(pares["ida"] < 2, 0.9, 0.1) - pares["ida"].to_numpy() / 1000


def _medir(pares, risco, contrato=CONTRATO_OK):
    return quality_gate.medir(pares, risco, TAXA, contrato).set_index("criterio")


def test_modelo_bom_e_aprovado(pares, risco_bom):
    criterios = quality_gate.medir(pares, risco_bom, TAXA, CONTRATO_OK)
    assert criterios["criterio"].tolist() == quality_gate.CRITERIOS
    assert criterios["passou"].all() and quality_gate.decidir(criterios) == quality_gate.APROVADO


def test_valores_sao_os_das_metricas(pares, risco_bom):
    criterios = _medir(pares, risco_bom)
    alvo, regra = pares["alvo"], metricas.risco_da_regra_simples(pares)
    na_lista = metricas.na_lista(risco_bom)
    pr_auc = [metricas.desempenho_da_ordenacao(alvo, r)["pr_auc"] for r in (risco_bom, regra)]
    assert criterios.loc["pr_auc_acima_da_regra_simples", "valor"] == pytest.approx(pr_auc[0] - pr_auc[1])
    assert criterios.loc["recall_na_lista", "valor"] == pytest.approx(na_lista[alvo == 1].mean())
    assert criterios.loc["ganho_de_brier", "valor"] == pytest.approx(((alvo - TAXA) ** 2).mean() - ((alvo - risco_bom) ** 2).mean())
    meninas = (alvo == 1) & (pares["genero"] == "F")
    assert criterios.loc["recall_na_lista_meninas", "valor"] == pytest.approx(na_lista[meninas].mean())


def test_limites_vem_da_configuracao(pares, risco_bom):
    limites = _medir(pares, risco_bom)["limite"]
    assert limites["recall_na_lista"] == config.CRITERIOS["recall_minimo_na_lista"] == 0.5
    assert limites["recall_na_lista_meninas"] == limites["recall_na_lista_meninos"] == config.CRITERIOS["recall_minimo_na_lista_por_genero"] == 0.4
    assert limites["pr_auc_acima_da_regra_simples"] == limites["ganho_de_brier"] == 0


def test_empate_com_a_regra_simples_reprova(pares):
    """O critério é ganhar da regra, e não empatar com ela."""
    regra = metricas.risco_da_regra_simples(pares)
    criterios = quality_gate.medir(pares, (regra - regra.min()) / 100, TAXA, CONTRATO_OK)
    linha = criterios.set_index("criterio").loc["pr_auc_acima_da_regra_simples"]
    assert linha["valor"] == 0 and not linha["passou"]
    assert quality_gate.decidir(criterios) == quality_gate.REPROVADO


def test_lista_que_nao_funciona_para_um_grupo_reprova(pares, risco_bom):
    """O recall geral pode estar bom e esconder um grupo inteiro fora da lista."""
    genero = np.where((pares["alvo"] == 1) & (pares.groupby("alvo").cumcount() < 3), "F", "M")
    so_meninas_caem = pares.assign(genero=genero)
    risco = np.where(genero == "F", 0.0, risco_bom)
    criterios = _medir(so_meninas_caem, risco)
    assert criterios.loc["recall_na_lista", "passou"] and criterios.loc["recall_na_lista_meninos", "passou"]
    assert criterios.loc["recall_na_lista_meninas", "valor"] == 0 and not criterios.loc["recall_na_lista_meninas", "passou"]


def test_grupo_sem_casos_reprova(pares, risco_bom):
    """Sem nenhum caso não dá para medir o grupo, e o que não foi medido não passa."""
    criterios = _medir(pares.assign(genero="M"), risco_bom)
    assert np.isnan(criterios.loc["recall_na_lista_meninas", "valor"]) and not criterios.loc["recall_na_lista_meninas", "passou"]


def test_probabilidade_ruim_reprova_mesmo_com_a_ordem_certa(pares, risco_bom):
    criterios = _medir(pares, 0.5 + risco_bom / 2)
    assert criterios.loc["recall_na_lista", "passou"] and criterios.loc["pr_auc_acima_da_regra_simples", "passou"]
    assert not criterios.loc["ganho_de_brier", "passou"]


def test_uma_falha_no_contrato_reprova(pares, risco_bom):
    criterios = quality_gate.medir(pares, risco_bom, TAXA, CONTRATO_OK.assign(passou=[True, False]))
    assert criterios.set_index("criterio").loc["falhas_no_contrato", "valor"] == 1
    assert quality_gate.decidir(criterios) == quality_gate.REPROVADO


def test_teste_com_dois_anos_e_recusado(risco_bom):
    todos = pares_de_exemplo()
    with pytest.raises(ValueError, match="um ano de origem só"):
        quality_gate.medir(todos, np.zeros(len(todos)), TAXA, CONTRATO_OK)


def test_criterio_que_falta_reprova(pares, risco_bom):
    criterios = quality_gate.medir(pares, risco_bom, TAXA, CONTRATO_OK)
    assert quality_gate.decidir(criterios.iloc[1:]) == quality_gate.REPROVADO


def test_registros_tem_uma_linha_por_criterio_com_a_identificacao(pares, risco_bom):
    criterios = quality_gate.medir(pares, risco_bom, TAXA, CONTRATO_OK)
    linhas = quality_gate.registros(criterios, "77", datetime(2026, 12, 14), "run1", "abc")
    assert linhas.columns.tolist() == [nome for nome, _, _ in quality_gate.COLUNAS]
    assert linhas["criterio"].tolist() == quality_gate.CRITERIOS
    assert set(linhas["ano_teste"]) == {config.ANO_TESTE} and set(linhas["impressao_digital"]) == {"abc"}
    # A decisão precisa ser a mesma depois que as linhas voltam da tabela
    assert quality_gate.decidir(linhas) == quality_gate.APROVADO


def test_segundo_modelo_no_mesmo_teste_e_barrado():
    historico = pd.DataFrame({"ano_teste": [2024, 2024], "impressao_digital": ["abc", "abc"], "run_modelo": ["run1", "run2"]})
    quality_gate.conferir_uso_do_teste(historico, "abc", 2024)
    with pytest.raises(RuntimeError, match="já foi usado com outro modelo.*run1"):
        quality_gate.conferir_uso_do_teste(historico, "def", 2024)
    # Com os pares do ano seguinte o teste é outro, e um modelo novo pode ser medido
    quality_gate.conferir_uso_do_teste(historico, "def", 2025)


def test_comparacao_separa_quem_o_modelo_ja_conhecia(pares, risco_bom):
    alunos = pares["id_aluno"].iloc[:50]
    tabela = quality_gate.comparar_com_a_regra(pares, risco_bom, alunos).set_index("grupo")
    assert tabela["alunos"].to_dict() == {"Todos": 75, "Já estavam no treino": 50, "Novos para o modelo": 25}
    for coluna in ("casos", "casos_na_lista"):
        assert tabela.loc["Todos", coluna] == tabela[coluna].iloc[1:].sum()
    # No exemplo a ordem do modelo é perfeita, e a da regra simples não diz nada
    assert tabela["pr_auc"].tolist() == pytest.approx([1, 1, 1]) and tabela.loc["Todos", "ganho_de"] > 0
    assert (tabela["recall_de"] <= tabela["recall"]).all() and (tabela["recall"] <= tabela["recall_ate"]).all()
    assert tabela.loc["Todos", "recall"] == pytest.approx(_medir(pares, risco_bom).loc["recall_na_lista", "valor"])


def test_comparacao_pula_grupo_sem_alunos(pares, risco_bom):
    tabela = quality_gate.comparar_com_a_regra(pares, risco_bom, pares["id_aluno"])
    assert tabela["grupo"].tolist() == ["Todos", "Já estavam no treino"]


def test_criterio_da_regra_simples_mostra_a_margem_de_erro(pares, risco_bom):
    """Passar por pouco e passar com folga são coisas diferentes, e quem lê o catálogo precisa ver isso."""
    todos = quality_gate.comparar_com_a_regra(pares, risco_bom, []).set_index("grupo").loc["Todos"]
    margem = [f"{todos[c]:.3f}".replace(".", ",").replace("-", "−") for c in ("ganho_de", "ganho_ate")]
    assert _medir(pares, risco_bom).loc["pr_auc_acima_da_regra_simples", "detalhe"].endswith(f"com ganho de {margem[0]} a {margem[1]} no intervalo de 95%")


def test_comparacao_das_listas_soma_todos_os_alunos(pares, risco_bom):
    tabela = quality_gate.comparar_listas(pares, risco_bom).set_index("lista")
    assert tabela["alunos"].sum() == len(pares) and tabela["casos"].sum() == pares["alvo"].sum()
    # As duas listas têm o mesmo tamanho, então quem sai de uma dá lugar a alguém na outra
    assert tabela.loc["Só na lista do modelo", "alunos"] == tabela.loc["Só na lista da regra simples", "alunos"]
    na_lista = tabela.loc[["Nas duas listas", "Só na lista do modelo"], "casos"].sum()
    assert na_lista == (metricas.na_lista(risco_bom) & (pares["alvo"] == 1)).sum()


def test_listas_iguais_ficam_em_um_grupo_so(pares):
    tabela = quality_gate.comparar_listas(pares, metricas.risco_da_regra_simples(pares))
    assert tabela["lista"].tolist() == ["Nas duas listas", "Em nenhuma"]
