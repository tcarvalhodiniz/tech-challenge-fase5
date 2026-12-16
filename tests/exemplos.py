"""Dados de exemplo usados em mais de um arquivo de teste."""

import json
from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import config, endpoint, features, modelo
from src.modelo import EntradaInvalida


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


class ErroDaApi(Exception):
    """Faz o papel do erro do SDK da Databricks, que traz a mensagem e o código do erro do servidor."""

    def __init__(self, mensagem: str, error_code: str = "BAD_REQUEST"):
        super().__init__(mensagem)
        self.error_code = error_code


class ApiFalsa:
    """Imita a API de Model Serving: guarda os endpoints e responde aos pedidos com o modelo de exemplo."""

    def __init__(self, modelo=None):
        self.endpoints, self.chamadas, self.pedidos, self.modelo = {}, [], [], modelo

    def __call__(self, metodo, caminho, body=None, **_):
        self.chamadas.append((metodo, caminho))
        nome = caminho.split("/")[-2 if caminho.endswith(("/config", "/invocations")) else -1]
        if (metodo, caminho) == ("GET", endpoint.API):
            return {"endpoints": [{"name": nome_} for nome_ in self.endpoints]}
        if metodo == "GET":
            return self.endpoints[nome]
        if (metodo, caminho) == ("POST", endpoint.API):
            self.endpoints[body["name"]] = {"name": body["name"], "state": {"ready": "NOT_READY", "config_update": "IN_PROGRESS"}, "pending_config": body["config"]}
            return {}
        if metodo == "PUT":
            self.endpoints[nome]["state"]["config_update"], self.endpoints[nome]["pending_config"] = "IN_PROGRESS", body
            return {}
        self.pedidos.append(json.loads(json.dumps(body, allow_nan=False)))  # o pedido precisa ser um JSON válido
        return self._prever(self.pedidos[-1])

    def terminar(self, nome=config.ENDPOINT):
        """A montagem acabou: a configuração pendente passa a responder."""
        descricao = self.endpoints[nome]
        descricao["config"] = descricao.pop("pending_config")
        descricao["state"] = {"ready": "READY", "config_update": "NOT_UPDATING"}

    def _prever(self, pedido):
        tabela = pd.DataFrame(pedido["dataframe_split"]["data"], columns=pedido["dataframe_split"]["columns"])
        faltam = [coluna for coluna in features.ENTRADAS if coluna not in tabela.columns]
        if faltam:  # o servidor confere as colunas pela assinatura antes de chamar o modelo
            raise ErroDaApi(f"Model is missing inputs {faltam}.")
        try:
            saida = self.modelo.prever(tabela[features.ENTRADAS].astype("float64"))
        except EntradaInvalida as erro:
            raise ErroDaApi(str(erro)) from erro
        return {"predictions": json.loads(saida.to_json(orient="records"))}
