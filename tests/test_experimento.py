"""Testes do registro com o MLflow de verdade, em uma pasta temporária. Sem o MLflow instalado, são pulados."""

import json

import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")

from src import contrato, experimento, features, quality_gate, treino
from src.modelo import SAIDAS, RiscoDeQuartzo
from tests.exemplos import pares_de_exemplo


@pytest.fixture(scope="module")
def registro(tmp_path_factory):
    endereco_anterior = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tmp_path_factory.mktemp("mlflow").as_uri())
    mlflow.set_experiment("teste")
    pares = pares_de_exemplo()
    medias = features.medias_do_ano(pares)
    X = features.para_o_modelo(pares, medias)
    enxutos = [treino.Candidato(c.nome, c.titulo, c.criar, {k: v[:1] for k, v in c.grade.items()}, c.aprende) for c in treino.CANDIDATOS[:2]]
    comparacao = treino.comparar(X, pares, enxutos, repeticoes=1)
    treinados = {c.nome: treino.treinar(c.nome, comparacao.parametros[c.nome], X, pares) for c in enxutos}
    parametros = experimento.parametros_do_treino(pares, {"workspace.passos_magicos.pares_alvo": 3})
    ids = experimento.registrar(
        comparacao, "regressao_logistica", treinados, medias, parametros, "Treino de teste",
        dados=[experimento.origem(pares, "workspace.passos_magicos.pares_alvo", 3, alvo="alvo")],
        etiquetas={"git_commit": "abc123"}, artefatos_do_escolhido={"analise": pd.DataFrame({"a": [1]})},
    )
    yield {"ids": ids, "comparacao": comparacao, "direto": RiscoDeQuartzo(treinados["regressao_logistica"], medias)}
    mlflow.set_tracking_uri(endereco_anterior)


def _run(registro, nome):
    return mlflow.get_run(registro["ids"][nome])


def test_run_principal_aponta_para_o_escolhido(registro):
    principal = _run(registro, "treino")
    assert principal.data.tags["run_escolhido"] == registro["ids"]["regressao_logistica"]
    assert principal.data.tags["git_commit"] == "abc123"
    assert principal.data.params["versao_pares_alvo"] == "3"


def test_run_aponta_para_a_versao_lida_mesmo_com_conteudo_igual(registro):
    """O MLflow junta tabelas de mesmo nome e conteúdo, então a versão precisa fazer parte do nome."""
    pares = pares_de_exemplo()
    with mlflow.start_run() as run:
        mlflow.log_input(experimento.origem(pares, "workspace.passos_magicos.pares_alvo", 4, alvo="alvo"))
    versoes = {}
    for id_do_run in (registro["ids"]["treino"], run.info.run_id):
        tabela = mlflow.get_run(id_do_run).inputs.dataset_inputs[0].dataset
        versoes[tabela.name] = json.loads(tabela.source)["delta_table_version"]
    assert versoes == {"pares_alvo@v3": 3, "pares_alvo@v4": 4}


def test_cada_modelo_tem_um_run_dentro_do_principal(registro):
    nomes = [treino.TAXA, treino.REGRA, "regressao_logistica", "regressao_do_inde"]
    assert list(registro["ids"]) == ["treino", *nomes]
    tags = {nome: _run(registro, nome).data.tags for nome in nomes}
    assert {t["mlflow.parentRunId"] for t in tags.values()} == {registro["ids"]["treino"]}
    assert [nome for nome in nomes if tags[nome]["escolhido"] == "sim"] == ["regressao_logistica"]


def test_run_de_cada_candidato_aponta_para_as_tabelas(registro):
    """O Unity Catalog monta a linhagem da versão registrada com as tabelas do run do modelo."""
    entradas = {nome: len(_run(registro, nome).inputs.dataset_inputs) for nome in registro["ids"]}
    assert entradas == {"treino": 1, treino.TAXA: 0, treino.REGRA: 0, "regressao_logistica": 1, "regressao_do_inde": 1}


def test_run_guarda_parametros_e_metricas_da_comparacao(registro):
    dados = _run(registro, "regressao_logistica").data
    linha = registro["comparacao"].modelos.set_index("modelo").loc["regressao_logistica"]
    assert dados.params == {nome: str(valor) for nome, valor in registro["comparacao"].parametros["regressao_logistica"].items()}
    assert dados.metrics["pr_auc_por_aluno"] == pytest.approx(linha["pr_auc_por_aluno"])
    # A regra simples não tem Brier, e uma métrica vazia não pode ir para o MLflow
    assert "brier_por_aluno" not in _run(registro, treino.REGRA).data.metrics


@pytest.fixture(scope="module")
def gravado(registro):
    return mlflow.pyfunc.load_model(f"runs:/{registro['ids']['regressao_logistica']}/{experimento.ARTEFATO}")


def test_modelo_gravado_preve_igual_ao_da_memoria(registro, gravado):
    entradas = contrato.exemplo().assign(ano=2023.0, fase=2.0)
    pd.testing.assert_frame_equal(gravado.predict(entradas), registro["direto"].prever(entradas))
    assert gravado.metadata.get_input_schema().input_names() == features.ENTRADAS
    assert gravado.metadata.get_output_schema().input_names() == [nome for nome, _, _ in SAIDAS]


def test_modelo_gravado_recusa_entrada_invalida_com_o_motivo(gravado):
    entradas = contrato.exemplo().assign(ano=2023.0, fase=2.0)
    with pytest.raises(mlflow.MlflowException, match="linha 1: ida precisa ir de 0 a 10") as erro:
        gravado.predict(entradas.assign(ida=65.0))
    assert erro.value.error_code == "INVALID_PARAMETER_VALUE"
    with pytest.raises(mlflow.MlflowException, match="ipv está vazio"):
        gravado.predict(entradas.assign(ipv=float("nan")))


def test_gate_acha_o_modelo_do_ultimo_treino(registro):
    # Os runs dos modelos são mais novos que o principal, mas só ele diz qual foi o escolhido
    principal, do_modelo = experimento.treino_para_avaliar(experimento="teste")
    assert [principal.info.run_id, do_modelo.info.run_id] == [registro["ids"]["treino"], registro["ids"]["regressao_logistica"]]
    assert experimento.treino_para_avaliar(registro["ids"]["treino"])[1].info.run_id == do_modelo.info.run_id


def test_sem_treino_o_gate_avisa(registro):
    mlflow.create_experiment("sem treino")
    with pytest.raises(RuntimeError, match="Rode o job treino"):
        experimento.treino_para_avaliar(experimento="sem treino")


def test_run_do_gate_e_o_do_modelo_apontam_um_para_o_outro(registro):
    pares = pares_de_exemplo().query("ano == 2023").reset_index(drop=True)
    criterios = quality_gate.medir(pares, 1 / (1 + pares["ida"]), 0.1, pd.DataFrame({"passou": [True]}))
    id_do_modelo = registro["ids"]["regressao_logistica"]
    id_do_gate = experimento.registrar_gate(
        criterios, "aprovado", id_do_modelo, "Gate de teste", dados=[experimento.origem(pares, "workspace.passos_magicos.pares_alvo", 3, alvo="alvo")],
        etiquetas={"git_commit": "abc123"}, medidas={"pr_auc": 0.5, "vazia": float("nan")},
    )
    do_gate, do_modelo = mlflow.get_run(id_do_gate).data, mlflow.get_run(id_do_modelo).data
    assert do_gate.tags["run_modelo"] == id_do_modelo and do_gate.tags["decisao"] == "aprovado"
    assert do_modelo.tags["run_quality_gate"] == id_do_gate and do_modelo.tags["quality_gate"] == "aprovado"
    assert do_gate.params["limite_recall_na_lista"] == "0.5"
    assert do_gate.metrics["recall_na_lista"] == pytest.approx(criterios.set_index("criterio").loc["recall_na_lista", "valor"])
    assert do_gate.metrics["teste_pr_auc"] == 0.5 and "teste_vazia" not in do_gate.metrics


def test_run_do_teste_do_endpoint(registro):
    id_do_teste = experimento.registrar_teste_do_endpoint(
        "Endpoint de teste", {"endpoint": "risco-quartzo", "versao_modelo": "1"}, {"falhas_no_contrato": 0, "vazia": float("nan")},
        {"contrato": pd.DataFrame({"caso": ["IPV vazio"], "passou": [True]})},
    )
    run = mlflow.get_run(id_do_teste)
    assert run.data.tags["etapa"] == "deploy" and run.data.tags["versao_modelo"] == "1"
    assert run.data.metrics == {"falhas_no_contrato": 0.0}
    assert [arquivo.path for arquivo in mlflow.MlflowClient().list_artifacts(id_do_teste, "tabelas")] == ["tabelas/contrato.csv"]


def test_run_do_monitoramento(registro):
    id_do_run = experimento.registrar_monitoramento(
        "Monitoramento de teste", {"versao_modelo": "1"}, {"psi_ipv_2025": 0.19, "recall_2024": float("nan")},
        {"sinais": pd.DataFrame({"medida": ["PSI de IPV"], "situacao": ["atenção"]})},
    )
    run = mlflow.get_run(id_do_run)
    assert run.data.tags["etapa"] == "monitoramento" and run.data.metrics == {"psi_ipv_2025": 0.19}
