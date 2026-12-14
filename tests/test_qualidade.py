import pandas as pd

from src import preparacao, qualidade


def _prepared(*linhas):
    """Prepared mínima e válida; cada linha sobrescreve os valores padrão."""
    padrao = {
        "ano": 2023, "ra": "RA-1", "genero": "F", "ano_nascimento": 2015, "idade": 8, "ano_ingresso": 2022,
        "tipo_escola": "publica", "escala_fase": "ate_2024", "fase": 2, "fase_ideal": 2, "defasagem": 0,
        "iaa": 8.0, "ieg": 8.0, "ips": 7.0, "ipp": 7.0, "ida": 6.0, "ipv": 7.0, "ian": 10.0,
        "nota_mat": 6.0, "nota_por": 6.0, "nota_ing": None, "inde": 7.4, "pedra": "Ametista",
        "inde_ano_anterior": None,
    }
    tabela = pd.DataFrame([{**padrao, **linha} for linha in linhas])
    for coluna in preparacao.NOMES:
        if coluna not in tabela:
            tabela[coluna] = None
    inteiros = ["ano", "ano_nascimento", "idade", "ano_ingresso", "fase", "fase_ideal", "defasagem"]
    tabela[inteiros] = tabela[inteiros].astype("Int64")
    tabela[qualidade.COLUNAS_ESCALA] = tabela[qualidade.COLUNAS_ESCALA].astype("float64")
    return tabela


def test_ajuste_leva_arredondamento_para_10_e_mantem_o_resto():
    df, ajustes = qualidade.ajustar_escala(_prepared({"iaa": 10.002}, {"ra": "RA-2", "ipv": 10.01}, {"ra": "RA-3", "ida": 10.5}))

    assert df["iaa"].max() == 10.0
    assert df["ipv"].max() == 10.0
    assert df["ida"].max() == 10.5
    assert sorted(a["checagem"] for a in ajustes) == ["arredondamento_acima_de_10:iaa", "arredondamento_acima_de_10:ipv"]


def test_checagens_bloqueantes_mandam_para_a_quarentena():
    df = _prepared({}, {"ra": "X1"}, {"ra": "RA-5"}, {"ra": "RA-5"}, {"ra": "RA-6", "ida": 10.5})
    aprovadas, quarentena, _ = qualidade.checar(df)

    assert aprovadas["ra"].tolist() == ["RA-1"]
    motivos = dict(zip(quarentena["ra"], quarentena["motivo"]))
    assert motivos == {"X1": "ra_invalido", "RA-5": "ra_repetido_no_ano", "RA-6": "valor_fora_de_0_a_10"}


def test_aviso_nao_tira_a_linha_da_tabela():
    df = _prepared({}, {"ra": "RA-2", "pedra": "Quartzo", "inde": 6.5}, {"ra": "RA-3", "inde": None, "pedra": None})
    aprovadas, quarentena, registros = qualidade.checar(df)

    assert len(aprovadas) == 3 and quarentena.empty
    contagem = {r["checagem"]: r["linhas"] for r in registros}
    assert contagem["pedra_diferente_do_corte_de_quartzo"] == 1
    assert contagem["idade_incoerente_com_nascimento"] == 0


def test_faixas_plausiveis():
    df = _prepared(
        {},
        {"ra": "RA-2", "idade": 45, "ano_nascimento": 1978},
        {"ra": "RA-3", "ano_ingresso": 2024},
        {"ra": "RA-4", "fase": 10, "defasagem": 8},
        {"ra": "RA-5", "ano": 2025, "escala_fase": "desde_2025", "fase": 10, "fase_ideal": 10, "ano_ingresso": 2024, "idade": 10},
        {"ra": "RA-6", "ano": 2025, "escala_fase": "desde_2025", "fase": 14, "fase_ideal": 10, "defasagem": 4,
         "ano_ingresso": 2024, "idade": 10},
    )
    _, quarentena, registros = qualidade.checar(df)

    assert quarentena.empty
    avisos = {}
    for r in registros:
        if r["tipo"] == "aviso":
            avisos[r["checagem"]] = avisos.get(r["checagem"], 0) + r["linhas"]
    assert avisos["idade_fora_da_faixa"] == 1
    assert avisos["ano_ingresso_fora_da_faixa"] == 1
    assert avisos["fase_fora_da_escala"] == 2  # fase 10 só existe na escala de 2025; a nova vai até 13


def _avisos_por_checagem(registros):
    avisos = {}
    for r in registros:
        if r["tipo"] == "aviso":
            avisos[r["checagem"]] = avisos.get(r["checagem"], 0) + r["linhas"]
    return avisos


def test_inde_conferido_pela_formula_de_cada_fase():
    casa_magica = {"ano": 2025, "escala_fase": "desde_2025", "fase": 11, "fase_ideal": 11, "ano_ingresso": 2024,
                   "idade": 10, "inde": 6.7, "pedra": "Ágata"}  # 0,5 x IDA + 0,1 x (IEG + IAA + IPS + ITP + OE)
    df = _prepared(
        {},                                                         # 7,4 pela fórmula padrão
        {"ra": "RA-2", "inde": 7.0},                                # longe da fórmula
        {"ra": "RA-3", "inde": 7.41},                               # dentro da tolerância
        {"ra": "RA-4", **casa_magica},
        {"ra": "RA-5", "ano": 2022, "idade": 7, "ipp": None},      # 2022 não tem IPP
        {"ra": "RA-6", "fase": 8, "fase_ideal": 8, "inde": 5.0, "pedra": "Quartzo"},  # fase sem fórmula
    )
    _, quarentena, registros = qualidade.checar(df)

    assert quarentena.empty
    assert _avisos_por_checagem(registros)["inde_diferente_da_formula"] == 1
    conferidas = {r["ano"]: (r["linhas"], r["detalhe"]) for r in registros if r["checagem"] == "inde_conferido_pela_formula"}
    assert conferidas == {2022: (0, "de 1 linhas com INDE"), 2023: (3, "de 4 linhas com INDE"), 2025: (1, "de 1 linhas com INDE")}


def test_possivel_aluno_repetido_com_outro_ra():
    df = _prepared(
        {},
        {"ra": "RA-2"},                                  # tudo igual ao RA-1
        {"ra": "RA-3", "ieg": 9.0, "inde": 7.6},         # um indicador diferente
        {"ra": "RA-4", "ano": 2024, "idade": 9},         # outro ano
        {"ra": "RA-5", "inde": None, "pedra": None},     # sem INDE não entra
        {"ra": "RA-6", "inde": None, "pedra": None},
    )
    aprovadas, quarentena, registros = qualidade.checar(df)

    assert len(aprovadas) == 6 and quarentena.empty
    assert _avisos_por_checagem(registros)["possivel_aluno_repetido"] == 2


def test_perfil_conta_nulos_e_pedras_por_ano():
    df = _prepared({}, {"ra": "RA-2", "pedra": "Quartzo", "inde": 5.1}, {"ra": "RA-3", "inde": None, "pedra": None})
    registros = {r["checagem"]: r for r in qualidade.perfil(df)}

    assert registros["linhas_no_ano"]["linhas"] == 3
    assert registros["nulos:inde"]["linhas"] == 1
    assert registros["pedra:Quartzo"]["linhas"] == 1
    assert registros["pedra:Quartzo"]["detalhe"] == "50.0% dos alunos com pedra"


def test_limite_da_quarentena():
    assert qualidade.excede_limite(3, 100)
    assert not qualidade.excede_limite(1, 100)
    assert qualidade.excede_limite(0, 0)
