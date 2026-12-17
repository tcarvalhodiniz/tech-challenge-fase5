import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src import config, features, metricas, monitoramento, quality_gate
from tests.exemplos import modelo_de_exemplo, pares_de_exemplo


@pytest.fixture(scope="module")
def alunos():
    # O modelo de exemplo só tem as médias de 2022 e 2023. Três alunos de 2023 ficam fora do contrato.
    tabela = pares_de_exemplo()
    tabela.loc[tabela.index[-2:], "idade"] = 25
    tabela.loc[tabela.index[-3], "ida"] = 65.0
    return tabela


def test_valor_no_limite_fica_na_faixa_de_cima():
    assert monitoramento.partes([0.0499, 0.05, 0.1499, 0.15], monitoramento.CORTES["probabilidade"]).tolist() == [0.25, 0.5, 0.25]
    assert monitoramento.partes([-0.5, 0, 0.5, 1, 2.5, 6], monitoramento.CORTES["anos_atraso"]).tolist() == pytest.approx([1 / 6, 2 / 6, 1 / 6, 1 / 6, 1 / 6])
    assert monitoramento.partes([10.0, 9.0, np.nan], monitoramento.CORTES["ida"])[-1] == 1.0  # o 10 entra na última faixa, e o vazio fica de fora


def test_psi():
    cortes = np.array([0, 1, 2, np.inf])
    assert monitoramento.psi([0.5, 1.5, 2.5], [0.5, 1.5, 2.5], cortes) == 0
    # Conta feita à mão: metade e metade contra 3/4 e 1/4
    esperado = (0.75 - 0.5) * math.log(0.75 / 0.5) + (0.25 - 0.5) * math.log(0.25 / 0.5)
    assert monitoramento.psi([0.5, 1.5], [0.5, 0.5, 0.5, 1.5], cortes) == pytest.approx(esperado)
    # Uma faixa vazia de um lado não dá divisão por zero
    assert monitoramento.psi([0.5] * 10, [2.5] * 10, cortes) > 1


@pytest.mark.parametrize("valor, pior_quando, esperado", [
    (0.05, "acima", "ok"), (0.10, "acima", "atenção"), (0.30, "acima", "alerta"),
    (0.60, "abaixo", "ok"), (0.45, "abaixo", "atenção"), (0.30, "abaixo", "alerta"),
])
def test_situacao(valor, pior_quando, esperado):
    limites = {"atenção": 0.10, "alerta": 0.25} if pior_quando == "acima" else {"atenção": 0.50, "alerta": 0.40}
    assert monitoramento.situacao(valor, limites, pior_quando) == esperado


def test_deriva_compara_cada_variavel(alunos):
    referencia = monitoramento.com_atraso(alunos[alunos["ano"] == 2022])
    assert (monitoramento.deriva(referencia, referencia)["psi"] == 0).all()
    mudou = referencia.assign(ipv=referencia["ipv"].clip(upper=3))
    tabela = monitoramento.deriva(referencia, mudou).set_index("variavel")
    assert tabela.index.tolist() == ["ida", "ieg", "ipv", "anos_atraso"]  # sem a chance, que o exemplo não tem
    assert tabela.loc["ipv", "psi"] > config.MONITORAMENTO["psi"]["alerta"] and tabela.loc["ida", "psi"] == 0
    assert tabela.loc["ipv", "media_atual"] < tabela.loc["ipv", "media_referencia"]


def test_anos_pendentes():
    disponiveis = [2022, 2023, 2024, 2025]
    assert monitoramento.anos_pendentes(disponiveis, []) == [2024, 2025]
    assert monitoramento.anos_pendentes(disponiveis, [2024, 2025]) == []
    assert monitoramento.anos_pendentes([*disponiveis, 2026], [2024, 2025]) == [2026]


def test_lote_preve_quem_segue_o_contrato_e_explica_quem_nao_segue(alunos):
    lote = monitoramento.prever_em_lote(alunos, modelo_de_exemplo().prever)
    recusados = lote["situacao"] == "recusada"
    assert recusados.sum() == (features.problemas(alunos[features.ENTRADAS]) != "").sum() > 0
    assert lote.loc[recusados, "motivo"].str.len().gt(0).all() and lote.loc[recusados, "probabilidade"].isna().all()
    assert lote.loc[~recusados, "probabilidade"].between(0, 1).all() and (lote.loc[~recusados, "motivo"] == "").all()
    for ano, do_ano in lote[~recusados].groupby("ano"):
        assert do_ano["na_lista"].sum() == metricas.na_lista(do_ano["probabilidade"]).sum()
    assert not lote.loc[recusados, "na_lista"].any()
    registros = monitoramento.registros_de_inferencia(lote, "123", datetime.now(timezone.utc), 1)
    assert registros.columns.tolist() == [nome for nome, _, _ in monitoramento.COLUNAS_INFERENCIAS]


def test_lote_sem_nenhum_aluno_valido_nao_chama_o_modelo(alunos):
    def nao_chama(_):
        raise AssertionError("o modelo não devia ser chamado")

    lote = monitoramento.prever_em_lote(alunos.head(3).assign(ida=50.0), nao_chama)
    assert (lote["situacao"] == "recusada").all() and not lote["na_lista"].any()


def test_sinais_de_dados(alunos):
    lote = monitoramento.prever_em_lote(alunos, modelo_de_exemplo().prever)
    sinal, = monitoramento.sinais_de_dados(2023, lote)
    assert sinal["valor"] == pytest.approx((lote["situacao"] == "recusada").mean())
    assert sinal["situacao"] == monitoramento.situacao(sinal["valor"], config.MONITORAMENTO["parte_recusada"])
    assert "idade e fase não combinam" in sinal["detalhe"]


def test_desempenho_real_repete_o_quality_gate(alunos):
    do_ano = alunos[alunos["ano"] == 2023]
    lote = monitoramento.prever_em_lote(do_ano, modelo_de_exemplo().prever)
    previstos = lote[lote["situacao"] == "prevista"]
    pares = do_ano[do_ano["id_aluno"].isin(previstos["id_aluno"])].reset_index(drop=True)
    sinais = pd.DataFrame(monitoramento.sinais_de_desempenho(2023, previstos, pares, 0.1)).set_index("medida")
    juntos = pares.merge(previstos[["id_aluno", "probabilidade"]], on="id_aluno")
    gate = quality_gate.medir(juntos, juntos["probabilidade"], 0.1, pd.DataFrame({"passou": pd.Series(dtype=bool)})).set_index("criterio")
    for criterio in ("recall_na_lista", "recall_na_lista_meninas", "recall_na_lista_meninos", "ganho_de_brier"):
        assert sinais.loc[criterio, "valor"] == pytest.approx(gate.loc[criterio, "valor"])
        assert sinais.loc[criterio, "situacao"] == ("ok" if gate.loc[criterio, "passou"] else "alerta")
    assert "falhas_no_contrato" not in sinais.index
    diferenca = sinais.loc["chegaram a Quartzo menos a chance média prevista", "valor"]
    assert diferenca == pytest.approx(juntos["alvo"].mean() - juntos["probabilidade"].mean())
    # Todos os previstos têm par, então ninguém da lista falta no ano seguinte
    assert sinais.loc["casos na lista feita com todos os alunos do ano", "detalhe"].endswith("; 0 alunos da lista não aparecem no ano seguinte")


def test_lista_do_ano_conta_quem_nao_aparece_no_ano_seguinte(alunos):
    do_ano = alunos[alunos["ano"] == 2023]
    previstos = monitoramento.prever_em_lote(do_ano, modelo_de_exemplo().prever).query("situacao == 'prevista'")
    da_lista = previstos.loc[previstos["na_lista"], "id_aluno"]
    pares = do_ano[do_ano["id_aluno"].isin(previstos["id_aluno"]) & (do_ano["id_aluno"] != da_lista.iloc[0])]
    sinal = pd.DataFrame(monitoramento.sinais_de_desempenho(2023, previstos, pares, 0.1)).set_index("medida").loc[
        "casos na lista feita com todos os alunos do ano"]
    assert sinal["detalhe"].endswith("; 1 aluno da lista não aparece no ano seguinte")


def test_ano_sem_resultado_fica_aguardando():
    sinal = monitoramento.aguardando(2025)
    assert sinal["situacao"] == "aguardando" and np.isnan(sinal["valor"]) and "PEDE de 2026" in sinal["detalhe"]


def _endpoint(pronto=True, versao="1"):
    return {"state": {"ready": "READY" if pronto else "NOT_READY"}, "config": {"served_entities": [{"entity_version": versao}]}}


@pytest.mark.parametrize("endpoint, app, esperado", [
    (_endpoint(), {"app_status": {"state": "RUNNING"}}, ["ok", "ok", "ok"]),
    (_endpoint(versao="2"), {"app_status": {"state": "RUNNING"}}, ["ok", "alerta", "ok"]),
    (_endpoint(pronto=False), {"app_status": {"state": "STOPPED"}}, ["alerta", "alerta", "atenção"]),
    (None, None, ["alerta", "alerta", "atenção"]),
])
def test_sinais_de_operacao(endpoint, app, esperado):
    assert [sinal["situacao"] for sinal in monitoramento.sinais_de_operacao(endpoint, 1, app)] == esperado


def test_app_desligado_traz_o_motivo_da_databricks():
    parado = {"app_status": {"state": "UNAVAILABLE"}, "compute_status": {"state": "STOPPED", "message": "App compute was stopped due to workspace or account status."}}
    assert monitoramento.sinais_de_operacao(_endpoint(), 1, parado)[-1]["detalhe"] == "desligado: App compute was stopped due to workspace or account status."
    assert monitoramento.sinais_de_operacao(_endpoint(), 1, None)[-1]["detalhe"] == "desligado: sem resposta da Databricks"


def test_tabela_de_sinais(alunos):
    linhas = [*monitoramento.sinais_de_deriva(2024, pd.DataFrame([{"variavel": "ipv", "psi": 0.19, "media_referencia": 7.6, "media_atual": 7.4}])),
              monitoramento.aguardando(2025)]
    tabela = monitoramento.tabela_de_sinais(linhas, "9", datetime.now(timezone.utc), 1)
    assert tabela.columns.tolist() == [nome for nome, _, _ in monitoramento.COLUNAS]
    assert tabela["situacao"].tolist() == ["atenção", "aguardando"] and tabela.loc[0, "medida"] == "PSI de IPV"
    assert tabela.loc[0, "detalhe"] == "média de 7,60 nos anos do treino e de 7,40 no ano"
    # Só as medidas com ano e valor vão para o MLflow, com nomes sem acento
    assert monitoramento.medidas_para_o_mlflow(tabela) == {"deriva_psi_de_ipv_2024": 0.19}
    operacao = monitoramento.tabela_de_sinais(monitoramento.sinais_de_operacao(None, 1, None), "9", datetime.now(timezone.utc), 1)
    assert monitoramento.medidas_para_o_mlflow(operacao) == {}
    nomes = monitoramento.medidas_para_o_mlflow(monitoramento.tabela_de_sinais(
        [monitoramento._linha(2024, "desempenho", "chegaram a Quartzo menos a chance média prevista", 0.035, "")], "9", datetime.now(timezone.utc), 1))
    assert list(nomes) == ["desempenho_chegaram_a_quartzo_menos_a_chance_media_prevista_2024"]


@pytest.mark.parametrize("psi, titulo", [
    ({"ipv": 0.19, "anos_atraso": 0.10, "ida": 0.08}, "Em 2025, o IPV e o atraso escolar pedem atenção, e nenhuma variável chegou ao alerta"),
    ({"ipv": 0.30, "ida": 0.05}, "Em 2025, o IPV mudou em relação aos anos do treino"),
    ({"ipv": 0.02, "ida": 0.05}, "Em 2025, as entradas e a chance prevista continuam parecidas com as dos anos do treino"),
])
def test_titulo_do_grafico_sai_da_tabela(psi, titulo):
    from src import graficos_monitoramento

    tabela = pd.DataFrame([{"ano": 2025, "variavel": variavel, "psi": valor} for variavel, valor in psi.items()])
    assert graficos_monitoramento.titulo_da_deriva(tabela, 2025) == titulo


def test_grafico_da_deriva():
    import matplotlib.pyplot as plt

    from src import graficos_monitoramento

    tabela = pd.DataFrame([
        {"ano": ano, "variavel": variavel, "psi": valor}
        for ano, valores in {2024: [0.07, 0.07, 0.11, 0.04, 0.05], 2025: [0.08, 0.07, 0.19, 0.10, 0.08]}.items()
        for variavel, valor in zip(monitoramento.CORTES, valores)
    ])
    figura = graficos_monitoramento.deriva_por_ano(tabela)
    # O título quebra em linhas conforme a fonte, que na Databricks é mais larga
    assert " ".join(figura.texts[0].get_text().split()).startswith("Em 2025, o IPV e o atraso escolar pedem atenção")
    assert [texto.get_text() for texto in figura.axes[0].get_legend().get_texts()] == ["2024", "2025"]
    plt.close("all")

