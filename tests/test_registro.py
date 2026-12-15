"""Testes do registro de modelos com o MLflow de verdade, em uma pasta temporária. Sem o MLflow instalado, são pulados."""

import pytest

mlflow = pytest.importorskip("mlflow")

from src import contrato, experimento, registro
from src.modelo import impressao_digital
from tests.exemplos import modelo_de_exemplo

NOME = "workspace.passos_magicos.modelo_de_teste"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Dois runs com o mesmo modelo, como em dois treinos seguidos."""
    antes = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    pasta = tmp_path_factory.mktemp("mlflow").as_uri()
    mlflow.set_tracking_uri(pasta)
    mlflow.set_registry_uri(pasta)
    mlflow.set_experiment("registro")
    direto, ids = modelo_de_exemplo(), []
    for _ in range(2):
        with mlflow.start_run() as run:
            experimento.guardar_modelo(direto.estimador, direto.medias)
        ids.append(run.info.run_id)
    yield ids
    mlflow.set_tracking_uri(antes[0])
    mlflow.set_registry_uri(antes[1])


def _alias():
    return int(mlflow.MlflowClient().get_model_version_by_alias(NOME, registro.ALIAS).version)


def test_versoes_e_alias(runs):
    primeira = registro.criar_versao(runs[0], "Primeira versão", {"git_commit": "abc123", "versao_pares_alvo": 13}, NOME)
    assert primeira == 1
    with pytest.raises(mlflow.MlflowException):  # criar a versão não basta: ela ainda precisa ser conferida
        _alias()
    registro.aprovar(primeira, NOME)
    assert _alias() == 1

    versao = mlflow.MlflowClient().get_model_version(NOME, "1")
    assert versao.run_id == runs[0] and versao.description == "Primeira versão"
    assert versao.tags == {"git_commit": "abc123", "versao_pares_alvo": "13"}
    assert "não deve ser usado" in mlflow.MlflowClient().get_registered_model(NOME).description.lower()

    # O mesmo run não vira outra versão, e o treino seguinte vira, sem mexer na que está em uso
    assert registro.criar_versao(runs[0], "Primeira versão", {}, NOME) == 1
    assert registro.criar_versao(runs[1], "Segunda versão", {}, NOME) == 2
    assert _alias() == 1
    registro.aprovar(2, NOME)
    assert _alias() == 2


def test_modelo_do_catalogo_e_o_mesmo_do_treino(runs):
    registro.aprovar(registro.criar_versao(runs[0], "Primeira versão", {}, NOME), NOME)
    entradas = contrato.exemplo().assign(ano=2023.0, fase=2.0)
    do_catalogo = mlflow.pyfunc.load_model(f"models:/{NOME}@{registro.ALIAS}")
    assert impressao_digital(do_catalogo.predict(entradas)) == impressao_digital(modelo_de_exemplo().prever(entradas))
    assert contrato.conferir(do_catalogo.predict, entradas)["passou"].all()
