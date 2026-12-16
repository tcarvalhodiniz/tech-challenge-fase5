"""Como o app apresenta a resposta do modelo: números em português, frases, faixas e a lista de acompanhamento.

Não depende do Streamlit nem do SDK da Databricks, para poder ser testado fora do app. Os campos, as faixas e
a regra da lista repetem o que está em src/, porque o app só leva a pasta app/. Os testes conferem que os
dois lados continuam iguais.
"""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd

# Os seis campos que o modelo recebe, com os limites do contrato (src/features.py)
CAMPOS = [
    {"nome": "ano", "rotulo": "Ano da PEDE", "minimo": 2022, "maximo": 2025, "inteiro": True, "padrao": 2025,
     "ajuda": "O modelo compara os indicadores com a média dos alunos deste ano."},
    {"nome": "idade", "rotulo": "Idade no ano", "minimo": 6, "maximo": 25, "inteiro": True, "padrao": 12,
     "ajuda": "A idade que o aluno completa no ano da PEDE."},
    {"nome": "fase", "rotulo": "Fase", "minimo": 0, "maximo": 10, "inteiro": True, "padrao": 5,
     "ajuda": "Fase do aluno no ano, com 0 para Alfa. Até 2024, a escala ia até a fase 7."},
    {"nome": "ida", "rotulo": "IDA", "minimo": 0, "maximo": 10, "inteiro": False, "padrao": 6.0,
     "ajuda": "Indicador de desempenho acadêmico."},
    {"nome": "ieg", "rotulo": "IEG", "minimo": 0, "maximo": 10, "inteiro": False, "padrao": 8.5,
     "ajuda": "Indicador de engajamento."},
    {"nome": "ipv", "rotulo": "IPV", "minimo": 0, "maximo": 10, "inteiro": False, "padrao": 7.5,
     "ajuda": "Indicador de ponto de virada."},
]
ENTRADAS = [campo["nome"] for campo in CAMPOS]
SAIDAS = ["probabilidade", "faixa", "contribuicao_ida", "contribuicao_ieg", "contribuicao_ipv", "contribuicao_anos_atraso"]

FAIXAS = {"alto": 0.15, "médio": 0.05}  # chance mínima de cada faixa, como em src/config.py
FRACAO_LISTA = 0.20  # parte dos alunos que entra na lista de acompanhamento
LIMITE_DE_ALUNOS = 5000  # por planilha, para o pedido ficar bem abaixo do limite de tamanho do endpoint
RELEVANTE = 0.5  # pontos percentuais; abaixo disso o indicador quase não mexe na chance

NOMES = {"ida": "IDA", "ieg": "IEG", "ipv": "IPV", "anos_atraso": "atraso escolar"}
ROTULOS = {
    "ida": "IDA (desempenho acadêmico)", "ieg": "IEG (engajamento)", "ipv": "IPV (ponto de virada)",
    "anos_atraso": "Atraso escolar",
}

# Parte dos alunos de cada faixa que chegou a Quartzo no teste (pares que saem de 2024), com o intervalo de
# 95%. Vem da seção 5 de docs/quality_gate.md.
NO_TESTE = {"alto": (0.46, 0.38, 0.54), "médio": (0.13, 0.09, 0.19), "baixo": (0.02, 0.01, 0.04)}

USO = (
    "A chance ajuda a decidir com quem a equipe conversa primeiro. Ela não diz a causa de uma queda e não serve "
    "para negar vaga ou bolsa, tirar aluno do programa ou avaliar professor. A decisão sobre cada aluno é da equipe."
)
SOBRE = [
    "O modelo é uma regressão logística treinada com os alunos que continuaram no programa de 2022 para 2023 e de "
    "2023 para 2024. Ele usa quatro informações: o IDA, o IEG e o IPV, cada um comparado com a média do ano, e o "
    "atraso escolar, que é a idade do aluno menos a idade esperada para a fase.",
    "No teste com os alunos de 2024, a lista com os 20% de maior chance pegou 67 dos 100 alunos que chegaram a "
    "Quartzo em 2025. Ordenar os alunos pelo INDE do ano pegou 64, quase o mesmo. O que o modelo acrescenta é a "
    "chance de cada aluno e o que mais pesou nela.",
    "A lista pegou menos casos entre as meninas (55%) do que entre os meninos (77%). Se a equipe quiser dar a mesma "
    "atenção aos dois grupos, pode montar uma lista de 20% para cada um.",
    "O modelo só avalia alunos de 2022 a 2025, porque compara os indicadores com a média do ano. Para os alunos de "
    "2026, vai ser preciso uma versão nova, depois que a PEDE desse ano sair.",
]
INCERTEZA = (
    "A chance é uma estimativa. No teste, ela saiu um pouco abaixo do que aconteceu (10,3% em média, contra 13,8% "
    "que chegaram a Quartzo). Por isso vale mais a faixa e a ordem entre os alunos do que o número exato."
)


class PlanilhaInvalida(ValueError):
    """A planilha não dá para mandar ao modelo. A mensagem diz o que corrigir."""


def numero(valor: float, casas: int = 1) -> str:
    """Número com vírgula decimal."""
    return f"{valor:.{casas}f}".replace(".", ",")


def percentual(chance: float) -> str:
    return f"{numero(chance * 100)}%"


def pontos(diferenca: float) -> str:
    """Diferença de chance em pontos percentuais, com sinal."""
    valor = round(diferenca * 100, 1)
    sinal = "+" if valor > 0 else "−" if valor < 0 else ""
    return f"{sinal}{numero(abs(valor))} {'ponto' if abs(valor) < 2 else 'pontos'}"


def contribuicoes(previsao: pd.Series) -> pd.DataFrame:
    """Uma linha por indicador, da que mais aumenta para a que mais reduz a chance, em pontos percentuais."""
    tabela = pd.DataFrame({
        "indicador": [ROTULOS[nome] for nome in NOMES],
        "pontos": [float(previsao[f"contribuicao_{nome}"]) * 100 for nome in NOMES],
        "nome": list(NOMES.values()),
    })
    tabela["sentido"] = np.where(tabela["pontos"] >= 0, "aumenta a chance", "reduz a chance")
    tabela["rotulo"] = [pontos(valor / 100).replace(" pontos", "").replace(" ponto", "") for valor in tabela["pontos"]]
    return tabela.sort_values("pontos", ascending=False, kind="stable", ignore_index=True)


def _juntar(linhas: pd.DataFrame) -> str:
    return " e ".join(f"{linha.nome} ({pontos(linha.pontos / 100)})" for linha in linhas.itertuples())


def explicar(previsao: pd.Series, ano: int) -> list[str]:
    """Frases que explicam a resposta: a chance, a faixa e o que mais pesou para cima e para baixo."""
    tabela = contribuicoes(previsao)
    sobem = tabela[tabela["pontos"] >= RELEVANTE].head(2)
    descem = tabela[tabela["pontos"] <= -RELEVANTE].iloc[::-1].head(2)
    frases = [f"Chance de estar em Quartzo em {int(ano) + 1}: {percentual(previsao['probabilidade'])}, risco {previsao['faixa']}."]
    if len(sobem):
        frases.append(f"O que mais aumentou a chance: {_juntar(sobem)}.")
    if len(descem):
        frases.append(f"O que mais reduziu a chance: {_juntar(descem)}.")
    if not len(sobem) and not len(descem):
        frases.append("Nenhum indicador mexeu mais de meio ponto na chance.")
    return frases


def no_teste(faixa: str) -> str:
    """O que aconteceu no teste com os alunos da mesma faixa."""
    parte, de, ate = NO_TESTE[faixa]
    return (
        f"No teste, {parte:.0%} dos alunos de 2024 com risco {faixa} chegaram a Quartzo em 2025 "
        f"(intervalo de 95%: de {de:.0%} a {ate:.0%})."
    )


def faixas_em_texto() -> str:
    alto, medio = (f"{FAIXAS[nome]:.0%}" for nome in ("alto", "médio"))
    return f"Risco alto a partir de {alto}, médio de {medio} a {alto} e baixo abaixo de {medio}."


def ler_planilha(conteudo: bytes) -> pd.DataFrame:
    """Lê o CSV enviado. Aceita vírgula ou ponto e vírgula entre as colunas e, com ponto e vírgula, vírgula decimal."""
    try:
        texto = conteudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = conteudo.decode("latin-1")
    if not texto.strip():
        raise PlanilhaInvalida("A planilha está vazia.")
    cabecalho = texto.splitlines()[0]
    separador = ";" if cabecalho.count(";") > cabecalho.count(",") else ","
    tabela = pd.read_csv(io.StringIO(texto), sep=separador, dtype=str, keep_default_na=False)
    tabela.columns = [str(coluna).strip().lower() for coluna in tabela.columns]
    faltam = [nome for nome in ENTRADAS if nome not in tabela.columns]
    if faltam:
        raise PlanilhaInvalida(f"Faltam as colunas {', '.join(faltam)}. A planilha precisa ter {', '.join(ENTRADAS)}.")
    if tabela.empty:
        raise PlanilhaInvalida("A planilha não tem nenhum aluno.")
    if len(tabela) > LIMITE_DE_ALUNOS:
        raise PlanilhaInvalida(f"A planilha tem {len(tabela)} alunos. Mande no máximo {LIMITE_DE_ALUNOS} por vez.")
    return tabela


def entradas(tabela: pd.DataFrame) -> pd.DataFrame:
    """Só os seis campos, como números. Texto que não é número fica vazio, e o modelo diz em que linha está."""
    numeros = tabela[ENTRADAS].apply(lambda coluna: pd.to_numeric(coluna.astype(str).str.strip().str.replace(",", "."), errors="coerce"))
    return numeros.astype("float64")


def na_lista(chances, fracao: float = FRACAO_LISTA) -> np.ndarray:
    """Os alunos de maior chance que entram na lista, com a mesma regra de src/metricas.py."""
    chances = np.asarray(chances, dtype=float)
    vagas = math.ceil(round(len(chances) * fracao, 6))
    marcados = np.zeros(len(chances), dtype=bool)
    marcados[np.argsort(-chances, kind="stable")[:vagas]] = True
    return marcados


def _o_que_mais_pesou(previsao: pd.Series) -> str:
    maior = contribuicoes(previsao).iloc[0]
    return f"{maior['nome']} ({pontos(maior['pontos'] / 100)})" if maior["pontos"] >= RELEVANTE else "nenhum indicador"


def montar_lista(tabela: pd.DataFrame, previsoes: pd.DataFrame, fracao: float = FRACAO_LISTA) -> pd.DataFrame:
    """Alunos do maior para o menor risco. A lista é montada separadamente para cada ano da planilha."""
    numeros = entradas(tabela).reset_index(drop=True)
    juntos = tabela.drop(columns=ENTRADAS).reset_index(drop=True).join(numeros).join(previsoes.reset_index(drop=True))
    juntos.insert(0, "linha", np.arange(1, len(juntos) + 1))
    ano = numeros["ano"].to_numpy()
    marcados = np.zeros(len(juntos), dtype=bool)
    for valor in np.unique(ano):
        marcados[ano == valor] = na_lista(juntos.loc[ano == valor, "probabilidade"], fracao)
    juntos["na_lista"] = marcados
    juntos["o_que_mais_pesou"] = [_o_que_mais_pesou(linha) for _, linha in juntos.iterrows()]
    return juntos.sort_values("probabilidade", ascending=False, kind="stable", ignore_index=True)


def para_baixar(lista: pd.DataFrame) -> pd.DataFrame:
    """A lista com nomes de coluna em português e a chance em porcentagem."""
    extras = [coluna for coluna in lista.columns if coluna not in ["linha", *ENTRADAS, *SAIDAS, "na_lista", "o_que_mais_pesou"]]
    saida = lista[["linha", *extras, *ENTRADAS]].copy()
    saida["chance_%"] = (lista["probabilidade"] * 100).round(1)
    saida["faixa"] = lista["faixa"]
    saida["na_lista_de_20%"] = np.where(lista["na_lista"], "sim", "não")
    saida["o_que_mais_pesou"] = lista["o_que_mais_pesou"]
    return saida


def para_csv(tabela: pd.DataFrame) -> bytes:
    """CSV com ponto e vírgula e vírgula decimal, que o Excel em português abre direto."""
    return tabela.to_csv(sep=";", decimal=",", index=False).encode("utf-8-sig")


def modelo_de_planilha() -> pd.DataFrame:
    """Três alunos inventados, no formato que o app aceita."""
    return pd.DataFrame({
        "aluno": ["Aluno A", "Aluno B", "Aluno C"], "ano": [2025, 2025, 2025], "idade": [12, 14, 10], "fase": [5, 4, 3],
        "ida": [7.5, 4.0, 6.0], "ieg": [9.0, 7.0, 8.6], "ipv": [8.0, 6.0, 7.4],
    })
