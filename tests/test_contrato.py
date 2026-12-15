import pandas as pd
import pytest

from src import contrato, features
from tests.exemplos import modelo_de_exemplo, pares_de_exemplo


@pytest.fixture(scope="module")
def prever():
    return modelo_de_exemplo().prever


@pytest.fixture(scope="module")
def entradas():
    # As idades e fases são sorteadas no exemplo, e algumas combinações ficam fora do contrato
    todas = pares_de_exemplo()[features.ENTRADAS]
    return todas[features.problemas(todas) == ""]


def test_modelo_certo_passa_em_todos_os_casos(prever, entradas):
    casos = contrato.conferir(prever, entradas)
    assert casos["passou"].all(), casos[~casos["passou"]].to_string()
    assert len(casos) == 6 and casos["caso"].iloc[0] == f"{len(entradas)} entradas corretas"


def test_o_exemplo_segue_o_contrato():
    assert (features.problemas(contrato.exemplo()) == "").all()


def test_cada_entrada_errada_e_recusada_pelo_contrato():
    """Os casos precisam ter um erro de verdade, senão o teste do endpoint não provaria nada."""
    for caso, (entrada, motivo) in contrato.entradas_erradas().items():
        if set(entrada.columns) == set(features.ENTRADAS):
            assert (features.problemas(entrada).str.contains(motivo)).all(), caso


def test_modelo_que_aceita_tudo_reprova(prever, entradas):
    """Sem o contrato, o modelo responderia a uma nota 65 como se ela existisse."""
    casos = contrato.conferir(lambda alunos: prever(entradas.head(len(alunos))), entradas)
    assert casos["passou"].tolist() == [True] + [False] * 5
    assert set(casos["resposta"].iloc[1:]) == {"aceitou a entrada"}


@pytest.mark.parametrize("estraga", [
    lambda saida: saida.assign(probabilidade=saida["probabilidade"] + 1),
    lambda saida: saida.assign(faixa="alto"),
    lambda saida: saida.assign(contribuicao_ida=float("nan")),
    lambda saida: saida.iloc[1:],
    lambda saida: saida.drop(columns="faixa"),
])
def test_resposta_fora_do_contrato_reprova(prever, entradas, estraga):
    casos = contrato.conferir(lambda alunos: estraga(prever(alunos)), entradas)
    assert casos["passou"].tolist() == [False] + [True] * 5


def test_erro_sem_o_motivo_nao_conta_como_recusa(prever, entradas):
    """Um defeito qualquer também levanta erro. Só vale a recusa que diz o que corrigir."""
    def quebrado(alunos: pd.DataFrame):
        if len(alunos) == 2:
            raise KeyError("falha interna")
        return prever(alunos)

    assert contrato.conferir(quebrado, entradas)["passou"].tolist() == [True] + [False] * 5


def _mlflow_recusa(motivo: str, prever):
    """Imita o MLflow, que confere as colunas antes do modelo e repete os dados e o esquema na mensagem."""
    def recusa(alunos: pd.DataFrame):
        if "idade" not in alunos:
            raise ValueError(f"Failed to enforce schema of data '   ano  fase' with schema '['ano': double, 'idade': double]'. Error: {motivo}")
        return prever(alunos)
    return recusa


def test_recusa_do_mlflow_mostra_so_o_motivo(prever, entradas):
    casos = contrato.conferir(_mlflow_recusa("Model is missing inputs ['idade'].", prever), entradas)
    assert casos["passou"].all() and casos["resposta"].iloc[-1] == "Model is missing inputs ['idade']."


def test_recusa_por_outro_motivo_nao_conta(prever, entradas):
    """O esquema cita a idade em qualquer recusa do MLflow, então não basta procurar o nome do campo."""
    casos = contrato.conferir(_mlflow_recusa("Incompatible input types for column ano.", prever), entradas)
    assert casos["passou"].tolist() == [True] * 5 + [False]


def test_casos_com_erro_nao_usam_alunos_da_base(prever, entradas):
    """A mensagem de recusa pode repetir a entrada, e ela fica gravada no MLflow."""
    vistos = []
    contrato.conferir(lambda alunos: vistos.append(alunos) or prever(alunos), entradas)
    inventados = contrato.exemplo()
    assert len(vistos) == 6
    for entrada in vistos[1:]:
        iguais = [coluna for coluna in entrada if entrada[coluna].equals(inventados[coluna])]
        assert len(iguais) >= len(features.ENTRADAS) - 1
