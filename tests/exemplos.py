"""Dados de exemplo usados em mais de um arquivo de teste."""

from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import features, modelo


def prepared_de_exemplo(*linhas):
    """Prepared mínima: cada linha precisa de ano e ra, e o resto tem valor padrão."""
    padrao = {
        "genero": "F", "ano_nascimento": 2012, "data_nascimento": date(2012, 5, 1), "idade": 11, "ano_ingresso": 2021,
        "tipo_escola": "publica", "fase": 2, "fase_ideal": 3, "defasagem": -1, "n_avaliacoes": 3,
        "iaa": 8.0, "ieg": 8.0, "ips": 7.5, "ipp": 7.5, "ida": 6.0, "ipv": 7.0, "ian": 5.0,
        "nota_mat": 6.0, "nota_por": 6.0, "nota_ing": None, "inde": 7.1, "pedra": "Ametista",
        "inde_ano_anterior": None, "pedra_ano_anterior": None,
    }
    tabela = pd.DataFrame([{**padrao, **linha, "_linha": i} for i, linha in enumerate(linhas, start=2)])
    tabela["escala_fase"] = tabela["ano"].map(lambda ano: "desde_2025" if ano >= 2025 else "ate_2024")
    tabela["inde_ano_anterior"] = tabela["inde_ano_anterior"].astype("float64")
    return tabela


def pares_de_exemplo():
    """150 pares de cem alunos, metade com par em 2022 e em 2023. O alvo é quem tem IDA abaixo de 2."""
    sorteio = np.random.default_rng(0)
    linhas = [(f"A-{i}", 2022) for i in range(75)] + [(f"A-{i}", 2023) for i in range(25, 100)]
    n = len(linhas)
    df = pd.DataFrame(linhas, columns=["id_aluno", "ano"]).assign(
        idade=sorteio.integers(9, 15, n), fase=sorteio.integers(0, 5, n), defasagem=-1, ano_ingresso=2021,
        genero=sorteio.choice(["F", "M"], n), tipo_escola="publica", pedra="Ametista",
        **{c: sorteio.uniform(0, 10, n).round(1) for c in ("ida", "ieg", "ipv", "ips", "iaa", "inde", "nota_mat", "nota_por")},
    )
    df["anos_atraso"] = features.montar(df)["anos_atraso"]
    df["inde_destino"] = 5 + df["ida"] / 2
    return df.assign(alvo=(df["inde_destino"] < 6).astype(int))


def modelo_de_exemplo():
    """Regressão logística treinada com os pares de exemplo, no formato que vai para o MLflow."""
    pares = pares_de_exemplo()
    medias = features.medias_do_ano(pares)
    return modelo.RiscoDeQuartzo(LogisticRegression().fit(features.para_o_modelo(pares, medias), pares["alvo"]), medias)
