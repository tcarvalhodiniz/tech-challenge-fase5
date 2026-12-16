"""Testes do app: as regras iguais às de src/, a leitura da resposta, a planilha, os erros e a tela."""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config, contrato, endpoint, features, metricas
from src.modelo import SAIDAS
from tests.exemplos import ApiFalsa, ErroDaApi, modelo_de_exemplo, pares_de_exemplo

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
import cliente  # noqa: E402
import leitura  # noqa: E402

# Respostas reais do endpoint para os dois alunos inventados (docs/deploy.md, seção 3)
RESPOSTAS = pd.DataFrame([
    {"probabilidade": 0.010424017088818387, "faixa": "baixo", "contribuicao_ida": -0.006000061936171971,
     "contribuicao_ieg": -0.00040773064294948556, "contribuicao_ipv": -0.006189513813015579, "contribuicao_anos_atraso": -0.009292325759277485},
    {"probabilidade": 0.5407764954794766, "faixa": "alto", "contribuicao_ida": 0.13552560093915322,
     "contribuicao_ieg": 0.038690307690358416, "contribuicao_ipv": 0.2596234808252265, "contribuicao_anos_atraso": 0.29662848177169565},
])


@pytest.fixture
def api():
    falsa = ApiFalsa(modelo_de_exemplo())
    endpoint.publicar(falsa, 1)
    falsa.terminar()
    return falsa


@pytest.fixture(scope="module")
def alunos():
    # O modelo de exemplo só tem as médias de 2022 e 2023, e algumas idades sorteadas não combinam com a fase
    todos = pares_de_exemplo()[features.ENTRADAS].astype("float64")
    return todos[features.problemas(todos) == ""].reset_index(drop=True)


# O app repete regras de src/, porque só leva a pasta app/. Estes testes cobram que continuem iguais.

def test_campos_seguem_o_contrato():
    assert [(c["nome"], c["minimo"], c["maximo"], c["inteiro"]) for c in leitura.CAMPOS] == [
        (nome, minimo, maximo, tipo == "INT") for nome, tipo, minimo, maximo, _ in features.CONTRATO
    ]
    padrao = pd.DataFrame([{c["nome"]: float(c["padrao"]) for c in leitura.CAMPOS}])
    assert features.problemas(padrao).tolist() == [""]


def test_saidas_faixas_e_lista_sao_as_de_src():
    assert leitura.SAIDAS == [nome for nome, _, _ in SAIDAS]
    assert leitura.FAIXAS == config.FAIXAS and leitura.FRACAO_LISTA == config.FRACAO_LISTA
    sorteio = np.random.default_rng(1)
    for tamanho in (1, 4, 5, 35, 101):
        chances = sorteio.choice([0.1, 0.2, 0.3], tamanho)  # com empates
        assert (leitura.na_lista(chances) == metricas.na_lista(chances)).all()


def test_numeros_do_teste_sao_os_do_documento():
    documento = (RAIZ / "docs" / "quality_gate.md").read_text(encoding="utf-8")
    for parte, de, ate in leitura.NO_TESTE.values():
        assert f"{parte:.0%} ({de:.0%} a {ate:.0%})" in documento
    for trecho in ("67 dos 100 casos", "64%", "55% (24 dos 44 casos)", "77% (43 dos 56 casos)", "10,3% em média", "13,8%"):
        assert trecho in documento, trecho
    sobre = " ".join(leitura.SOBRE)
    assert "67 dos 100" in sobre and "pegou 64" in sobre and "(55%)" in sobre and "(77%)" in sobre


def test_pedido_e_o_mesmo_do_endpoint():
    entradas = contrato.exemplo().assign(ipv=[np.nan, 6.0])
    assert cliente.corpo(entradas) == endpoint.corpo(entradas)
    assert cliente.caminho(config.ENDPOINT) == endpoint.caminho_das_chamadas()


def test_app_preve_o_mesmo_que_o_modelo(api, alunos):
    previsoes, resposta = cliente.prever(api, alunos, config.ENDPOINT)
    pd.testing.assert_frame_equal(previsoes, modelo_de_exemplo().prever(alunos), check_exact=False, rtol=1e-12)
    assert len(resposta["predictions"]) == len(alunos)


def test_versao_servida(api):
    assert cliente.versao_servida(api, config.ENDPOINT) == f"{config.MODELO}, versão 1"
    assert cliente.versao_servida(api, "outro") is None


class Timeout(Exception):
    """Como a ReadTimeout do requests, sem código de erro."""


@pytest.mark.parametrize("erro, esperado", [
    (ErroDaApi("linha 2: ida precisa ir de 0 a 10"), "O modelo recusou a entrada: linha 2: ida precisa ir de 0 a 10."),
    (ErroDaApi("Failed to enforce schema of data 'ano fase' with schema '['idade': double]'. Error: Model is missing inputs ['idade', 'ipv']."),
     "O modelo recusou a entrada: faltam as colunas idade, ipv."),
    (ErroDaApi("sem acesso", "PERMISSION_DENIED"), "O app não tem permissão para consultar o modelo."),
    (ErroDaApi("não existe", "RESOURCE_DOES_NOT_EXIST"), f"O endpoint {config.ENDPOINT} não foi encontrado."),
    (ErroDaApi("ligando", "TEMPORARILY_UNAVAILABLE"), "O modelo demorou para responder."),
    (Timeout("Read timed out. (read timeout=60)"), "O modelo demorou para responder."),
    (ValueError("falha qualquer"), "Não foi possível consultar o modelo: falha qualquer"),
])
def test_erro_vira_mensagem_para_a_pessoa(erro, esperado):
    def chamar(*_, **__):
        raise erro

    with pytest.raises(cliente.ErroDoModelo) as recusa:
        cliente.prever(chamar, contrato.exemplo(), config.ENDPOINT)
    assert str(recusa.value).startswith(esperado)


def test_numeros_em_portugues():
    assert leitura.percentual(0.5407764954794766) == "54,1%" and leitura.percentual(0.010424) == "1,0%"
    assert leitura.pontos(0.29662848) == "+29,7 pontos" and leitura.pontos(-0.006) == "−0,6 ponto"
    assert leitura.pontos(0.0004) == "0,0 ponto" and leitura.pontos(0.02) == "+2,0 pontos"
    assert leitura.faixas_em_texto() == "Risco alto a partir de 15%, médio de 5% a 15% e baixo abaixo de 5%."


def test_explicacao_dos_alunos_do_exemplo():
    assert leitura.explicar(RESPOSTAS.iloc[0], 2025) == [
        "Chance de estar em Quartzo em 2026: 1,0%, risco baixo.",
        "O que mais reduziu a chance: atraso escolar (−0,9 ponto) e IPV (−0,6 ponto).",
    ]
    assert leitura.explicar(RESPOSTAS.iloc[1], 2025) == [
        "Chance de estar em Quartzo em 2026: 54,1%, risco alto.",
        "O que mais aumentou a chance: atraso escolar (+29,7 pontos) e IPV (+26,0 pontos).",
    ]
    perto = RESPOSTAS.iloc[0].copy()
    perto[[f"contribuicao_{nome}" for nome in leitura.NOMES]] = [0.001, -0.002, 0.0, 0.004]
    assert leitura.explicar(perto, 2024)[1:] == ["Nenhum indicador mexeu mais de meio ponto na chance."]


def test_contribuicoes_em_ordem_e_com_sentido():
    tabela = leitura.contribuicoes(RESPOSTAS.iloc[1])
    assert tabela["nome"].tolist() == ["atraso escolar", "IPV", "IDA", "IEG"]
    assert tabela["rotulo"].tolist() == ["+29,7", "+26,0", "+13,6", "+3,9"] and set(tabela["sentido"]) == {"aumenta a chance"}
    assert leitura.no_teste("alto") == "No teste, 46% dos alunos de 2024 com risco alto chegaram a Quartzo em 2025 (intervalo de 95%: de 38% a 54%)."


def test_planilha_com_virgula_ou_ponto_e_virgula():
    exemplo = leitura.modelo_de_planilha()
    do_app = leitura.ler_planilha(leitura.para_csv(exemplo))  # ponto e vírgula e vírgula decimal
    com_virgula = leitura.ler_planilha(exemplo.to_csv(index=False).encode())
    for tabela in (do_app, com_virgula):
        pd.testing.assert_frame_equal(leitura.entradas(tabela), exemplo[leitura.ENTRADAS].astype("float64"))
        assert tabela["aluno"].tolist() == exemplo["aluno"].tolist()
    assert (features.problemas(leitura.entradas(do_app)) == "").all()


@pytest.mark.parametrize("conteudo, mensagem", [
    (b"", "A planilha está vazia."),
    (b"aluno;ano;fase;ida;ieg;ipv\nA;2025;5;7;8;7\n", "Faltam as colunas idade."),
    (b"ano,idade,fase,ida,ieg,ipv\n", "A planilha não tem nenhum aluno."),
    (("ano,idade,fase,ida,ieg,ipv\n" + "2025,12,5,7,8,7\n" * 5001).encode(), "A planilha tem 5001 alunos."),
])
def test_planilha_com_problema(conteudo, mensagem):
    with pytest.raises(leitura.PlanilhaInvalida, match=mensagem):
        leitura.ler_planilha(conteudo)


def test_texto_que_nao_e_numero_e_recusado_pelo_modelo_com_a_linha(api):
    tabela = leitura.ler_planilha(b"ano;idade;fase;ida;ieg;ipv\n2023;12;3;6,5;8;7\n2023;12;3;seis;8;7\n")
    with pytest.raises(cliente.ErroDoModelo, match="linha 2: ida está vazio ou não é um número"):
        cliente.prever(api, leitura.entradas(tabela), config.ENDPOINT)


def test_lista_vai_do_maior_para_o_menor_risco_e_nao_manda_o_nome(api, alunos):
    tabela = alunos.astype(str).assign(aluno=[f"Aluno {i}" for i in range(len(alunos))])
    previsoes, _ = cliente.prever(api, leitura.entradas(tabela), config.ENDPOINT)
    assert api.pedidos[-1]["dataframe_split"]["columns"] == features.ENTRADAS
    lista = leitura.montar_lista(tabela, previsoes)
    assert lista["probabilidade"].is_monotonic_decreasing
    assert lista.set_index("linha").loc[1, "aluno"] == "Aluno 0"
    for ano, do_ano in lista.groupby("ano"):
        assert do_ano["na_lista"].sum() == metricas.na_lista(do_ano["probabilidade"]).sum()
        assert do_ano.loc[do_ano["na_lista"], "probabilidade"].min() >= do_ano.loc[~do_ano["na_lista"], "probabilidade"].max()
    saida = leitura.para_baixar(lista)
    assert saida.columns.tolist() == ["linha", "aluno", *features.ENTRADAS, "chance_%", "faixa", "na_lista_de_20%", "o_que_mais_pesou"]
    assert set(saida["na_lista_de_20%"]) == {"sim", "não"}


# A tela, rodada com o Streamlit e com uma API falsa no lugar do SDK da Databricks. O aviso de tema vem de dentro do
# Streamlit, com o Altair 5.5.
sem_aviso_do_altair = pytest.mark.filterwarnings("ignore::DeprecationWarning:streamlit.elements.vega_charts")

@pytest.fixture
def tela(api, monkeypatch):
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    sdk = types.ModuleType("databricks.sdk")
    sdk.WorkspaceClient = lambda: types.SimpleNamespace(api_client=types.SimpleNamespace(do=api))
    monkeypatch.setitem(sys.modules, "databricks", types.ModuleType("databricks"))
    monkeypatch.setitem(sys.modules, "databricks.sdk", sdk)
    st.cache_resource.clear()
    st.cache_data.clear()
    tela = AppTest.from_file(str(RAIZ / "app" / "app.py"), default_timeout=60)
    tela.run()
    assert not tela.exception
    return tela


def _preencher(tela, **valores):
    tela.selectbox(key="ano").set_value(valores.pop("ano"))
    for nome, valor in valores.items():
        tela.number_input(key=nome).set_value(valor)
    tela.button[0].click()
    tela.run()


@sem_aviso_do_altair
def test_tela_mostra_a_chance_explicada(tela):
    assert "não serve para negar vaga ou bolsa" in tela.info[0].value
    assert f"{config.MODELO}, versão 1" in " ".join(legenda.value for legenda in tela.caption)
    _preencher(tela, ano=2023, idade=12, fase=3, ida=4.0, ieg=7.0, ipv=6.0)
    esperado = modelo_de_exemplo().prever(pd.DataFrame([{"ano": 2023, "idade": 12, "fase": 3, "ida": 4.0, "ieg": 7.0, "ipv": 6.0}]).astype("float64"))
    assert not tela.exception and not tela.error
    assert tela.subheader[0].value == f"{leitura.percentual(esperado['probabilidade'].iloc[0])} de chance, risco {esperado['faixa'].iloc[0]}"
    assert any(legenda.value.startswith("Chance de estar em Quartzo em 2024.") for legenda in tela.caption)


@sem_aviso_do_altair
def test_tela_mostra_o_motivo_da_recusa(tela):
    _preencher(tela, ano=2023, idade=12, fase=9, ida=6.0, ieg=8.0, ipv=7.0)
    assert [erro.value for erro in tela.error] == ["O modelo recusou a entrada: fase precisa ir de 0 a 7 até 2024."]
    assert not tela.subheader


@sem_aviso_do_altair
def test_tela_da_lista(api, alunos):
    """O envio do arquivo não roda no teste do Streamlit. A tela recebe a lista já montada, como o app monta."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    tabela = alunos.astype(str).assign(aluno=[f"Aluno {i}" for i in range(len(alunos))])
    resultado = leitura.montar_lista(tabela, cliente.prever(api, leitura.entradas(tabela), config.ENDPOINT)[0])

    def roteiro(resultado):
        import app

        app.mostrar_lista(resultado)

    tela = AppTest.from_function(roteiro, args=(resultado,), default_timeout=60)
    tela.run()
    assert not tela.exception
    assert tela.markdown[0].value.startswith(f"{len(resultado)} alunos. A lista de acompanhamento tem os {int(resultado['na_lista'].sum())}")
    assert tela.dataframe[0].value.columns.tolist() == leitura.para_baixar(resultado).columns.tolist()
