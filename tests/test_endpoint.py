import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config, contrato, endpoint, features
from src.modelo import SAIDAS, impressao_digital
from tests.exemplos import ApiFalsa, modelo_de_exemplo, pares_de_exemplo


@pytest.fixture
def api():
    return ApiFalsa(modelo_de_exemplo())


@pytest.fixture(scope="module")
def entradas():
    # O modelo de exemplo só tem as médias de 2022 e 2023, e algumas idades sorteadas não combinam com a fase
    todas = pares_de_exemplo()[features.ENTRADAS].astype("float64")
    return todas[features.problemas(todas) == ""]


def test_configuracao_serve_uma_versao_em_cpu_pequena_que_desliga_sem_uso():
    entidade, = endpoint.configuracao(3)["served_entities"]
    assert entidade == {
        "name": "risco_quartzo-3", "entity_name": config.MODELO, "entity_version": "3", "workload_size": "Small", "scale_to_zero_enabled": True,
    }


def test_publicar_cria_o_endpoint_e_espera_ficar_pronto(api):
    assert endpoint.estado(api) is None and endpoint.versao_servida(None) is None
    assert endpoint.publicar(api, 1) == "criado"
    assert endpoint.versao_servida(endpoint.estado(api)) is None  # ainda montando
    api.terminar()
    assert endpoint.versao_servida(endpoint.esperar(api, dormir=lambda _: None)) == 1


def test_publicar_troca_a_versao_so_quando_precisa(api):
    endpoint.publicar(api, 1)
    api.terminar()
    assert endpoint.publicar(api, 1) == "sem mudança"
    assert endpoint.publicar(api, 2) == "atualizado"
    # Durante a troca, a versão 1 continua respondendo
    assert endpoint.versao_servida(endpoint.estado(api)) == 1
    with pytest.raises(RuntimeError, match="já está sendo atualizado"):
        endpoint.publicar(api, 3)
    api.terminar()
    assert endpoint.versao_servida(endpoint.estado(api)) == 2


def test_publicar_refaz_a_configuracao_que_mudou_a_mao(api):
    endpoint.publicar(api, 1)
    api.terminar()
    api.endpoints[config.ENDPOINT]["config"]["served_entities"][0]["scale_to_zero_enabled"] = False
    assert endpoint.publicar(api, 1) == "atualizado"


def test_esperar_para_com_o_motivo_quando_a_montagem_falha(api):
    endpoint.publicar(api, 1)
    descricao = api.endpoints[config.ENDPOINT]
    descricao["state"]["config_update"] = "UPDATE_FAILED"
    descricao["pending_config"]["served_entities"][0]["state"] = {"deployment_state_message": "Falha ao instalar scikit-learn"}
    with pytest.raises(RuntimeError, match="Falha ao instalar scikit-learn"):
        endpoint.esperar(api, dormir=lambda _: None)


def test_esperar_tem_limite_de_tempo(api):
    endpoint.publicar(api, 1)
    tempos = iter(range(0, 10_000, 600))
    with pytest.raises(TimeoutError, match="não ficou pronto em 45 minutos"):
        endpoint.esperar(api, relogio=lambda: next(tempos), dormir=lambda _: None)


def test_corpo_e_um_json_valido_com_null_no_campo_vazio():
    entradas = contrato.exemplo().assign(ipv=[np.nan, 6.0])
    pedido = json.loads(json.dumps(endpoint.corpo(entradas), allow_nan=False))["dataframe_split"]
    assert pedido["columns"] == features.ENTRADAS
    assert pedido["data"][0][-1] is None and pedido["data"][1] == [2025.0, 14.0, 4.0, 4.0, 7.0, 6.0]


def test_endpoint_preve_o_mesmo_que_o_modelo(api, entradas):
    endpoint.publicar(api, 1)
    api.terminar()
    saida = endpoint.prever(api, entradas)
    assert saida.columns.tolist() == [nome for nome, _, _ in SAIDAS] and saida.index.equals(entradas.index)
    pd.testing.assert_frame_equal(saida, modelo_de_exemplo().prever(entradas), check_exact=False, rtol=1e-12)
    assert impressao_digital(saida) == impressao_digital(modelo_de_exemplo().prever(entradas))


def test_contrato_pelo_endpoint(api, entradas):
    endpoint.publicar(api, 1)
    api.terminar()
    casos = contrato.conferir(lambda alunos: endpoint.prever(api, alunos), entradas)
    assert casos["passou"].all(), casos.to_string()
    assert ("POST", endpoint.caminho_das_chamadas()) in api.chamadas


def test_medir_tempo_conta_cada_chamada(api, entradas):
    endpoint.publicar(api, 1)
    api.terminar()
    relogio = iter([0.0, 0.2, 1.0, 1.5])
    tempos = endpoint.medir_tempo(api, entradas.head(1), 2, relogio=lambda: next(relogio))
    assert tempos.tolist() == pytest.approx([0.2, 0.5])


def test_pedido_da_documentacao_e_o_dos_alunos_inventados():
    arquivo = Path(__file__).resolve().parents[1] / "docs" / "exemplos" / "pedido.json"
    assert json.loads(arquivo.read_text(encoding="utf-8")) == endpoint.corpo(contrato.exemplo())
