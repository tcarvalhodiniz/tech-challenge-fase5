import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import modelo
from tests.exemplos import modelo_de_exemplo


def _alunos(*linhas):
    padrao = {"ano": 2023, "idade": 12, "fase": 2, "ida": 5.0, "ieg": 5.0, "ipv": 5.0}
    return pd.DataFrame([{**padrao, **linha} for linha in linhas])


@pytest.fixture(scope="module")
def risco():
    return modelo_de_exemplo()


def test_saida_tem_uma_linha_por_aluno_e_as_colunas_do_contrato(risco):
    saida = risco.prever(_alunos({"ida": 0.5}, {"ida": 9.0}))
    assert saida.columns.tolist() == [nome for nome, _, _ in modelo.SAIDAS]
    assert saida["probabilidade"].between(0, 1).all()
    # No exemplo, quem chega a Quartzo é quem tem IDA baixo
    assert saida["faixa"].tolist() == ["alto", "baixo"]


def test_aluno_recebe_o_mesmo_risco_sozinho_ou_com_a_turma(risco):
    turma = _alunos({"ida": 1.0}, {"ida": 7.0, "ano": 2022}, {"idade": 14})
    sozinhos = pd.concat([risco.prever(turma.iloc[[i]]) for i in range(len(turma))])
    pd.testing.assert_frame_equal(risco.prever(turma), sozinhos)


def test_contribuicao_compara_com_o_aluno_tipico(risco):
    media = risco.medias.loc[2023]
    # Na média do ano e com 1 ano de atraso (12 anos na fase 2 dão 1,5; na fase 1, com 10 anos, 1)
    tipico = {"fase": 1, "idade": 10, "ida": media["ida"], "ieg": media["ieg"], "ipv": media["ipv"]}
    saida = risco.prever(_alunos(tipico, {**tipico, "ida": 0.0}))
    contribuicoes = saida[[c for c in saida if c.startswith("contribuicao_")]]
    assert contribuicoes.iloc[0].tolist() == pytest.approx([0, 0, 0, 0])
    # O IDA baixo explica toda a diferença de risco entre os dois alunos
    assert contribuicoes.iloc[1]["contribuicao_ida"] == pytest.approx(saida["probabilidade"].iloc[1] - saida["probabilidade"].iloc[0])
    assert contribuicoes.iloc[1].drop("contribuicao_ida").tolist() == pytest.approx([0, 0, 0])


def test_faixas_de_risco():
    assert modelo.faixa_de_risco([0.0, 0.049, 0.05, 0.149, 0.15, 1.0]).tolist() == ["baixo", "baixo", "médio", "médio", "alto", "alto"]


@pytest.mark.parametrize("entradas, aviso", [
    (_alunos({}, {"ida": 11}), "linha 2: ida precisa ir de 0 a 10"),
    (_alunos({"ipv": None}), "linha 1: ipv está vazio ou não é um número"),
    (_alunos({"ano": 2026}), "linha 1: ano precisa ir de 2022 a 2025"),
    (_alunos({}).drop(columns="idade"), "Faltam campos na entrada: idade"),
    (_alunos({}).iloc[:0], "A entrada não tem nenhum aluno"),
])
def test_entrada_invalida_e_recusada_com_o_motivo(risco, entradas, aviso):
    with pytest.raises(modelo.EntradaInvalida) as erro:
        risco.prever(entradas)
    assert str(erro.value) == aviso


def test_aviso_de_muitas_linhas_e_cortado(risco):
    with pytest.raises(modelo.EntradaInvalida) as erro:
        risco.prever(_alunos(*[{"ida": -1}] * 13))
    assert str(erro.value).count("ida precisa ir de 0 a 10") == modelo.LINHAS_NO_AVISO
    assert str(erro.value).endswith("e mais 3 linhas com problema")


def test_impressao_digital_muda_quando_o_modelo_muda():
    def digital(*chances):
        return modelo.impressao_digital(pd.DataFrame({"probabilidade": chances}))

    assert digital(0.2, 0.5) == digital(0.2, 0.5) and len(digital(0.2, 0.5)) == 12
    # Uma diferença que some no arredondamento do computador não troca o código, mas uma de verdade troca
    assert digital(0.2, 0.5) == digital(0.2 + 1e-12, 0.5)
    assert len({digital(0.2, 0.5), digital(0.2001, 0.5), digital(0.5, 0.2)}) == 3


def test_chance_pela_regressao_do_inde():
    X = pd.DataFrame({"ida": np.linspace(0, 10, 50)})
    sobe_e_desce = np.tile([0.5, -0.5], 25)
    estimador = modelo.RiscoPeloINDE(alpha=1e-6).fit(X, 1 + X["ida"].to_numpy() + sobe_e_desce)
    chance = estimador.predict_proba(pd.DataFrame({"ida": [2.0, 5.0, 8.0]}))
    # O INDE previsto é o IDA mais 1: com IDA 5 ele fica em cima do corte de 6
    assert chance[1, 1] == pytest.approx(0.5, abs=0.02)
    assert chance[0, 1] > 0.99 and chance[2, 1] < 0.01
    assert chance.sum(axis=1) == pytest.approx([1, 1, 1])


def test_modelo_carrega_so_com_os_pacotes_do_endpoint():
    """O endpoint instala só os pacotes de experimento.PACOTES, e um import a mais quebraria o deploy."""
    codigo = "import sys, src.modelo; print(sorted({'matplotlib', 'openpyxl'} & set(sys.modules)))"
    raiz = Path(__file__).resolve().parents[1]
    saida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, cwd=raiz, check=True)
    assert saida.stdout.strip() == "[]"
