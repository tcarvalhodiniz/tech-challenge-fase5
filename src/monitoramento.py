"""Monitoramento do modelo em uso: os dados que chegam, a deriva, as chances previstas e o desempenho real.

Cada ano da PEDE é comparado com os anos do treino. O desempenho real só aparece um ano depois, quando a PEDE
seguinte mostra quem chegou a Quartzo. Os limites estão em config.MONITORAMENTO e em config.CRITERIOS, e o
plano completo, em docs/monitoramento.md.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable

import numpy as np
import pandas as pd

from . import config, features, metricas, modelo, quality_gate

OK, ATENCAO, ALERTA, AGUARDANDO, INFORMACAO = "ok", "atenção", "alerta", "aguardando", "informação"
MINIMO = 1e-4  # parte mínima de cada faixa no PSI, para uma faixa vazia não virar divisão por zero

# Faixas fixas do PSI, com o limite de baixo dentro da faixa. Os indicadores vão de 0 a 10. O atraso fica em anos
# completos, porque desde 2025 quase todo valor é inteiro, e faixas de meio ano mediriam a troca da escala de
# fases, e não uma mudança nos alunos. A chance usa as três faixas de risco. Os indicadores centrados na média do
# ano ficam de fora: o teto de 10 do IEG vira um valor diferente a cada ano e infla o índice.
CORTES = {
    "ida": np.r_[np.arange(0, 10.0), np.inf],
    "ieg": np.r_[np.arange(0, 10.0), np.inf],
    "ipv": np.r_[np.arange(0, 10.0), np.inf],
    "anos_atraso": np.array([-np.inf, 0, 1, 2, 3, np.inf]),
    "probabilidade": np.array([0, config.FAIXAS["médio"], config.FAIXAS["alto"], np.inf]),
}
NOMES = {"ida": "IDA", "ieg": "IEG", "ipv": "IPV", "anos_atraso": "atraso escolar", "probabilidade": "chance prevista"}
SAIDAS = [nome for nome, _, _ in modelo.SAIDAS]

COLUNAS_INFERENCIAS = [
    ("id_execucao", "STRING", "Execução do job que fez a previsão"),
    ("feito_em", "TIMESTAMP", "Data e hora da previsão, em UTC"),
    ("modelo", "STRING", "Modelo no Unity Catalog"),
    ("versao_modelo", "INT", "Versão do modelo que o endpoint servia"),
    ("endpoint", "STRING", "Endpoint que fez a previsão"),
    ("id_aluno", "STRING", "Aluno, com o mesmo id das outras tabelas do projeto"),
    ("ano", "INT", "Ano da PEDE de onde saem as entradas. A previsão vale para o ano seguinte"),
    ("idade", "INT", "Entrada: idade que o aluno completa no ano"),
    ("fase", "INT", "Entrada: fase do aluno na escala do ano"),
    ("ida", "DOUBLE", "Entrada: indicador de desempenho acadêmico"),
    ("ieg", "DOUBLE", "Entrada: indicador de engajamento"),
    ("ipv", "DOUBLE", "Entrada: indicador de ponto de virada"),
    ("situacao", "STRING", "prevista, ou recusada quando a linha não segue o contrato"),
    ("motivo", "STRING", "Por que a linha foi recusada. Vazio quando foi prevista"),
    *modelo.SAIDAS,
    ("na_lista", "BOOLEAN", "Se o aluno está entre os 20% de maior chance do ano"),
]

COLUNAS = [
    ("id_execucao", "STRING", "Execução do job de monitoramento"),
    ("medido_em", "TIMESTAMP", "Data e hora da medida, em UTC"),
    ("versao_modelo", "INT", "Versão do modelo em uso"),
    ("ano", "INT", "Ano da PEDE medido. Vazio nas medidas de operação"),
    ("tipo", "STRING", "dados, deriva, desempenho ou operação"),
    ("medida", "STRING", "O que foi medido"),
    ("valor", "DOUBLE", "Valor medido"),
    ("atencao", "DOUBLE", "Limite de atenção"),
    ("alerta", "DOUBLE", "Limite de alerta"),
    ("pior_quando", "STRING", "acima ou abaixo: de que lado do limite o sinal piora"),
    ("situacao", "STRING", "ok, atenção, alerta, aguardando ou informação"),
    ("detalhe", "STRING", "Contas por trás do valor"),
]


def _pct(valor: float) -> str:
    return f"{valor:.0%}"


def _numero(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}".replace(".", ",").replace("-", "−")


def partes(valores, cortes) -> np.ndarray:
    """Parte dos valores em cada faixa. Vazios ficam de fora."""
    valores = np.asarray(valores, dtype=float)
    valores = valores[~np.isnan(valores)]
    faixas = np.searchsorted(cortes, valores, side="right") - 1
    dentro = faixas[(faixas >= 0) & (faixas < len(cortes) - 1)]
    return np.bincount(dentro, minlength=len(cortes) - 1) / max(len(valores), 1)


def psi(referencia, atual, cortes) -> float:
    """Índice de estabilidade da população: quanto a distribuição atual se afastou da de referência."""
    r, a = (np.maximum(partes(valores, cortes), MINIMO) for valores in (referencia, atual))
    return float(np.sum((a - r) * np.log(a / r)))


def situacao(valor: float, limites: dict, pior_quando: str = "acima") -> str:
    """ok, atenção ou alerta, conforme o lado do limite em que o valor está."""
    if pior_quando == "acima":
        return ALERTA if valor >= limites["alerta"] else ATENCAO if valor >= limites.get("atenção", np.inf) else OK
    return ALERTA if valor < limites["alerta"] else ATENCAO if valor < limites.get("atenção", -np.inf) else OK


def com_atraso(alunos: pd.DataFrame) -> pd.DataFrame:
    """Os alunos com o atraso escolar calculado como no modelo."""
    return alunos.assign(anos_atraso=features.montar(alunos[features.ENTRADAS])["anos_atraso"].to_numpy())


def deriva(referencia: pd.DataFrame, atual: pd.DataFrame) -> pd.DataFrame:
    """PSI e média de cada variável monitorada, do ano atual contra a referência."""
    linhas = [
        {"variavel": nome, "psi": psi(referencia[nome], atual[nome], cortes),
         "media_referencia": float(referencia[nome].mean()), "media_atual": float(atual[nome].mean())}
        for nome, cortes in CORTES.items() if nome in referencia and nome in atual
    ]
    return pd.DataFrame(linhas)


def anos_pendentes(disponiveis, ja_previstos, treino=config.ANOS_TREINO) -> list[int]:
    """Anos que ainda não têm previsão da versão em uso. Os anos do treino ficam de fora, porque o modelo já os viu."""
    return sorted(set(int(ano) for ano in disponiveis) - set(int(ano) for ano in ja_previstos) - set(treino))


def prever_em_lote(alunos: pd.DataFrame, prever: Callable[[pd.DataFrame], pd.DataFrame], fracao: float = config.FRACAO_LISTA) -> pd.DataFrame:
    """Uma linha por aluno: a previsão de quem segue o contrato e o motivo de quem não segue.

    `prever` recebe as entradas e devolve as colunas de modelo.SAIDAS, como endpoint.prever. A lista de
    acompanhamento é montada em cada ano, só com os alunos previstos.
    """
    motivo = features.problemas(alunos[features.ENTRADAS]).to_numpy()
    validos = motivo == ""
    lote = alunos[["id_aluno", *features.ENTRADAS]].reset_index(drop=True)
    lote = lote.assign(situacao=np.where(validos, "prevista", "recusada"), motivo=motivo, faixa=None)
    for nome in SAIDAS:
        if nome != "faixa":
            lote[nome] = np.nan
    if validos.any():
        previsoes = prever(lote.loc[validos, features.ENTRADAS].astype("float64"))
        for nome in SAIDAS:
            lote.loc[validos, nome] = previsoes[nome].to_numpy()
    lote["na_lista"] = False
    for ano in np.unique(lote.loc[validos, "ano"]):
        do_ano = validos & (lote["ano"] == ano).to_numpy()
        lote.loc[do_ano, "na_lista"] = metricas.na_lista(lote.loc[do_ano, "probabilidade"], fracao)
    return lote


def registros_de_inferencia(lote: pd.DataFrame, id_execucao: str, feito_em, versao: int, endpoint: str = config.ENDPOINT) -> pd.DataFrame:
    """O lote no formato da tabela inferencias."""
    extras = {"id_execucao": id_execucao, "feito_em": feito_em, "modelo": config.MODELO, "versao_modelo": int(versao), "endpoint": endpoint}
    return lote.assign(**extras)[[nome for nome, _, _ in COLUNAS_INFERENCIAS]]


def _linha(ano, tipo: str, medida: str, valor: float, detalhe: str, limites: dict | None = None, pior_quando: str = "acima", estado: str | None = None) -> dict:
    limites = limites or {}
    if estado is None:
        estado = situacao(valor, limites, pior_quando) if limites else INFORMACAO
    return {
        "ano": ano, "tipo": tipo, "medida": medida, "valor": float(valor), "atencao": limites.get("atenção"), "alerta": limites.get("alerta"),
        "pior_quando": pior_quando if limites else None, "situacao": estado, "detalhe": detalhe,
    }


def sinais_de_dados(ano: int, lote: pd.DataFrame) -> list[dict]:
    """Parte dos alunos do ano que o contrato recusou, com os motivos mais comuns."""
    recusados = lote[lote["situacao"] == "recusada"]
    motivos = recusados["motivo"].str.split("; ").explode().value_counts()
    texto = "; ".join(f"{motivo} ({n})" for motivo, n in motivos.head(3).items()) or "nenhum"
    return [_linha(ano, "dados", "parte recusada pelo contrato", len(recusados) / max(len(lote), 1),
                   f"{len(recusados)} de {len(lote)} alunos. Motivos: {texto}", config.MONITORAMENTO["parte_recusada"])]


def sinais_de_deriva(ano: int, tabela: pd.DataFrame) -> list[dict]:
    """O PSI de cada variável, com a média de referência e a do ano."""
    return [
        _linha(ano, "deriva", f"PSI de {NOMES[linha.variavel]}", linha.psi,
               f"média de {_numero(linha.media_referencia)} nos anos do treino e de {_numero(linha.media_atual)} no ano",
               config.MONITORAMENTO["psi"])
        for linha in tabela.itertuples()
    ]


def sinais_de_desempenho(ano: int, previstos: pd.DataFrame, pares: pd.DataFrame, taxa_do_treino: float) -> list[dict]:
    """O que aconteceu com os alunos do ano, quando a PEDE seguinte já saiu.

    `previstos` são os alunos do ano com previsão e a marca da lista. `pares` são os pares do ano com o alvo. Os
    critérios do quality gate são recalculados nos pares, como no teste. A lista do ano é a que foi feita com todos
    os alunos, antes de saber quem continuaria no programa. Quem não aparece no ano seguinte fica fora dos pares.
    """
    juntos = pares.merge(previstos[["id_aluno", "probabilidade", "na_lista"]], on="id_aluno", how="inner", validate="one_to_one")
    risco = juntos["probabilidade"].to_numpy(dtype=float)
    criterios = quality_gate.medir(juntos, risco, taxa_do_treino, pd.DataFrame({"passou": pd.Series(dtype=bool)}))
    comparacao = quality_gate.comparar_com_a_regra(juntos, risco, []).iloc[0]
    linhas = []
    for criterio in criterios[criterios["criterio"] != "falhas_no_contrato"].itertuples():
        estado = OK if criterio.passou else ALERTA
        if criterio.criterio == "pr_auc_acima_da_regra_simples" and criterio.passou and comparacao["ganho_de"] <= 0:
            estado = ATENCAO  # ganhou da regra simples, mas dentro da margem de erro
        linhas.append(_linha(ano, "desempenho", criterio.criterio, criterio.valor, criterio.detalhe,
                             {"alerta": criterio.limite}, "abaixo", estado))
    diferenca = comparacao["observado"] - comparacao["previsto"]
    linhas.append(_linha(
        ano, "desempenho", "chegaram a Quartzo menos a chance média prevista", diferenca,
        f"o modelo previa {_pct(comparacao['previsto'])} em média e {_pct(comparacao['observado'])} chegaram a Quartzo",
        config.MONITORAMENTO["diferenca_da_chance"], estado=situacao(abs(diferenca), config.MONITORAMENTO["diferenca_da_chance"]),
    ))
    na_lista, casos = previstos["na_lista"].to_numpy(dtype=bool), juntos["alvo"].to_numpy(dtype=int) == 1
    pegos = int((casos & juntos["na_lista"].to_numpy(dtype=bool)).sum())
    fora = int(na_lista.sum() - previstos.loc[na_lista, "id_aluno"].isin(set(pares["id_aluno"])).sum())
    linhas.append(_linha(
        ano, "desempenho", "casos na lista feita com todos os alunos do ano", pegos / max(casos.sum(), 1),
        f"{pegos} dos {casos.sum()} casos estavam na lista de {na_lista.sum()} alunos; {fora} "
        f"{'aluno da lista não aparece' if fora == 1 else 'alunos da lista não aparecem'} no ano seguinte",
        {"alerta": config.CRITERIOS["recall_minimo_na_lista"]}, "abaixo",
    ))
    return linhas


def aguardando(ano: int) -> dict:
    return _linha(ano, "desempenho", "resultado do ano seguinte", np.nan, f"a PEDE de {ano + 1} ainda não saiu", estado=AGUARDANDO)


def sinais_de_operacao(estado_do_endpoint: dict | None, versao_aprovada: int, estado_do_app: dict | None) -> list[dict]:
    """O endpoint está pronto e serve a versão aprovada, e o app está ligado."""
    pronto = bool(estado_do_endpoint) and estado_do_endpoint.get("state", {}).get("ready") == "READY"
    entidades = (estado_do_endpoint or {}).get("config", {}).get("served_entities", [])
    servida = int(entidades[0]["entity_version"]) if pronto and len(entidades) == 1 else None
    ligado = bool(estado_do_app) and estado_do_app.get("app_status", {}).get("state") == "RUNNING"
    # A Free Edition para o app 24 horas depois de ligado, e às vezes antes; a mensagem da Databricks diz o motivo
    motivo = (estado_do_app or {}).get("compute_status", {}).get("message") or "sem resposta da Databricks"
    return [
        _linha(None, "operação", "endpoint pronto", float(pronto), f"endpoint {config.ENDPOINT}: {'pronto' if pronto else 'fora do ar'}",
               estado=OK if pronto else ALERTA),
        _linha(None, "operação", "endpoint serve a versão aprovada", float(servida == versao_aprovada),
               f"serve a versão {servida}; a aprovada é a {versao_aprovada}", estado=OK if servida == versao_aprovada else ALERTA),
        _linha(None, "operação", "app ligado", float(ligado),
               "ligado" if ligado else f"desligado: {motivo}", estado=OK if ligado else ATENCAO),
    ]


def medidas_para_o_mlflow(tabela: pd.DataFrame) -> dict[str, float]:
    """As medidas de cada ano com nomes que o MLflow aceita: sem acento e sem espaço."""
    def nome(linha) -> str:
        texto = unicodedata.normalize("NFKD", f"{linha.tipo} {linha.medida} {int(linha.ano)}").encode("ascii", "ignore").decode()
        return "_".join(texto.lower().split())

    return {nome(linha): float(linha.valor) for linha in tabela.itertuples() if pd.notna(linha.ano) and pd.notna(linha.valor)}


def tabela_de_sinais(linhas: list[dict], id_execucao: str, medido_em, versao: int) -> pd.DataFrame:
    """Os sinais no formato da tabela monitoramento."""
    tabela = pd.DataFrame(linhas).assign(id_execucao=id_execucao, medido_em=medido_em, versao_modelo=int(versao))
    return tabela[[nome for nome, _, _ in COLUNAS]]
