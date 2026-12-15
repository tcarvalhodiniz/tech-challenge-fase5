"""Deploy da versão aprovada no Model Serving e chamadas ao endpoint.

O endpoint serve uma versão do modelo registrado no Unity Catalog. Ele roda em CPU, no menor tamanho, e
desliga depois de 30 minutos sem chamadas. Quando está desligado, a primeira chamada demora mais.

As funções recebem `chamar`, que faz a chamada à API da Databricks e devolve o JSON da resposta. Nos
notebooks é o `api_client.do` do SDK da Databricks, que já vem autenticado; nos testes, uma função falsa.
Assim nenhum token aparece no código, e o resto do projeto não depende do SDK.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pandas as pd

from . import config, modelo

Chamar = Callable[..., dict]

API = "/api/2.0/serving-endpoints"
TAMANHO = "Small"  # o menor tamanho em CPU, com até 4 pedidos ao mesmo tempo
ESPERA_MAXIMA = 45 * 60  # segundos; a Databricks fala em uns 10 minutos para criar e dá 30 para montar o ambiente
PRONTO = {"ready": "READY", "config_update": "NOT_UPDATING"}
FALHOU = ("UPDATE_FAILED", "UPDATE_CANCELED")
CAMPOS = ("entity_name", "entity_version", "workload_size", "scale_to_zero_enabled")


def caminho_das_chamadas(nome: str = config.ENDPOINT) -> str:
    """O caminho que recebe os pedidos de previsão. O endereço completo é o do workspace seguido dele."""
    return f"/serving-endpoints/{nome}/invocations"


def configuracao(versao: int, modelo_registrado: str = config.MODELO) -> dict:
    """Uma versão só, com todo o tráfego, em CPU pequena que desliga sem uso."""
    return {"served_entities": [{
        "name": f"{modelo_registrado.split('.')[-1]}-{versao}", "entity_name": modelo_registrado, "entity_version": str(versao),
        "workload_size": TAMANHO, "scale_to_zero_enabled": True,
    }]}


def estado(chamar: Chamar, nome: str = config.ENDPOINT) -> dict | None:
    """O endpoint como a API descreve, ou None se ele não existe."""
    if not any(endpoint["name"] == nome for endpoint in chamar("GET", API).get("endpoints", [])):
        return None
    return chamar("GET", f"{API}/{nome}")


def _servidas(descricao: dict) -> list[dict]:
    return descricao.get("config", {}).get("served_entities", [])


def versao_servida(descricao: dict | None) -> int | None:
    """A versão que responde às chamadas agora. Vazio se o endpoint não existe ou ainda não ficou pronto."""
    if not descricao or descricao.get("state", {}).get("ready") != "READY" or len(_servidas(descricao)) != 1:
        return None
    return int(_servidas(descricao)[0]["entity_version"])


def _pronto(descricao: dict) -> bool:
    return all(descricao.get("state", {}).get(chave) == valor for chave, valor in PRONTO.items())


def _ja_serve(descricao: dict, versao: int) -> bool:
    """O endpoint está pronto e serve a versão com a configuração de `configuracao`."""
    esperado = configuracao(versao)["served_entities"]
    atual = [{campo: entidade.get(campo) for campo in CAMPOS} for entidade in _servidas(descricao)]
    return _pronto(descricao) and atual == [{campo: entidade[campo] for campo in CAMPOS} for entidade in esperado]


def publicar(chamar: Chamar, versao: int, nome: str = config.ENDPOINT) -> str:
    """Cria o endpoint ou troca a versão servida, sem esperar ficar pronto. Devolve o que foi feito.

    Durante a troca, a versão anterior continua respondendo. Ela só sai quando a nova fica pronta.
    """
    descricao = estado(chamar, nome)
    if descricao is None:
        chamar("POST", API, body={"name": nome, "config": configuracao(versao), "tags": [{"key": "projeto", "value": "passos-magicos"}]})
        return "criado"
    if _ja_serve(descricao, versao):
        return "sem mudança"
    if descricao.get("state", {}).get("config_update") == "IN_PROGRESS":
        raise RuntimeError(f"O endpoint {nome} já está sendo atualizado. Espere terminar antes de publicar outra versão.")
    chamar("PUT", f"{API}/{nome}/config", body=configuracao(versao))
    return "atualizado"


def _motivo_da_falha(descricao: dict) -> str:
    """As mensagens que a Databricks deixa em cada versão servida quando a montagem falha."""
    entidades = descricao.get("pending_config", {}).get("served_entities", []) + _servidas(descricao)
    mensagens = [entidade.get("state", {}).get("deployment_state_message", "") for entidade in entidades]
    return " | ".join(mensagem for mensagem in mensagens if mensagem) or "sem mensagem da Databricks"


def esperar(
    chamar: Chamar, nome: str = config.ENDPOINT, limite: float = ESPERA_MAXIMA, intervalo: float = 30,
    relogio: Callable[[], float] = time.monotonic, dormir: Callable[[float], None] = time.sleep,
) -> dict:
    """Espera o endpoint ficar pronto, sem atualização pendente. Para com o motivo se a montagem falhar."""
    inicio = relogio()
    while True:
        descricao = chamar("GET", f"{API}/{nome}")
        if descricao.get("state", {}).get("config_update") in FALHOU:
            raise RuntimeError(f"A atualização do endpoint {nome} falhou: {_motivo_da_falha(descricao)}")
        if _pronto(descricao):
            return descricao
        if relogio() - inicio > limite:
            raise TimeoutError(f"O endpoint {nome} não ficou pronto em {limite / 60:.0f} minutos. Último estado: {descricao.get('state')}")
        dormir(intervalo)


def corpo(entradas: pd.DataFrame) -> dict:
    """O pedido no formato dataframe_split. Campo vazio vai como null, que o JSON aceita."""
    tabela = entradas.astype(object).where(entradas.notna(), None)
    return {"dataframe_split": {"columns": [str(coluna) for coluna in tabela.columns], "data": tabela.to_numpy().tolist()}}


def resposta(corpo_da_resposta: dict, indice: pd.Index | None = None) -> pd.DataFrame:
    """As previsões numa tabela com as colunas de modelo.SAIDAS, uma linha por aluno, na ordem do pedido."""
    tabela = pd.DataFrame(corpo_da_resposta["predictions"])[[nome for nome, _, _ in modelo.SAIDAS]]
    if indice is not None:
        tabela.index = indice
    return tabela


def prever(chamar: Chamar, entradas: pd.DataFrame, nome: str = config.ENDPOINT) -> pd.DataFrame:
    """Manda os alunos para o endpoint e devolve uma linha por aluno.

    Entrada fora do contrato volta como erro 400, com o motivo na mensagem.
    """
    return resposta(chamar("POST", caminho_das_chamadas(nome), body=corpo(entradas)), entradas.index)


def medir_tempo(chamar: Chamar, entradas: pd.DataFrame, vezes: int, nome: str = config.ENDPOINT, relogio=time.perf_counter) -> pd.Series:
    """Segundos de cada chamada com as mesmas entradas, do pedido até a resposta."""
    tempos = []
    for _ in range(vezes):
        inicio = relogio()
        prever(chamar, entradas, nome)
        tempos.append(relogio() - inicio)
    return pd.Series(tempos, name="segundos")
