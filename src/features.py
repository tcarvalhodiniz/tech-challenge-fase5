"""Entradas do modelo: o contrato, a transformação e a tabela de features.

O modelo recebe seis campos do aluno e usa quatro features. Cada linha é calculada só com os valores
dela e com a média do ano, que o modelo leva junto. Assim o resultado é o mesmo no treino, com a base
inteira, e no endpoint, com um aluno por vez. O que é aprendido com os alunos do treino, como a
padronização, fica no pipeline do modelo. As escolhas estão explicadas em docs/features.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, pares, preparacao

# O que o modelo recebe: (nome, tipo, mínimo, máximo, descrição)
CONTRATO = [
    ("ano", "INT", config.ANOS[0], config.ANOS[-1], "Ano da PEDE, que define a escala de fases e a média de comparação"),
    ("idade", "INT", 6, 25, "Idade que o aluno completa no ano"),
    ("fase", "INT", 0, 10, "Fase do aluno na escala do ano, com 0 para Alfa"),
    ("ida", "DOUBLE", 0, 10, "Indicador de desempenho acadêmico"),
    ("ieg", "DOUBLE", 0, 10, "Indicador de engajamento"),
    ("ipv", "DOUBLE", 0, 10, "Indicador de ponto de virada"),
]
ENTRADAS = [nome for nome, *_ in CONTRATO]

INDICADORES = ["ida", "ieg", "ipv"]
FEATURES = INDICADORES + ["anos_atraso"]

# Cada aba publica os indicadores com uma precisão diferente (o IPV tem três casas em 2022 e uma em
# 2025). Com uma casa só, as decimais deixam de indicar de que ano veio o valor.
CASAS_DECIMAIS = 1

# Idade esperada em cada fase. Até 2024 é a idade que a associação usou para definir a fase ideal em
# 2022 e 2023; onde a fase cobre duas idades, vale a média. Desde 2025 há uma fase por ano escolar, e a
# idade é o ano escolar mais 5, como no exemplo do documento da PEDE 2025 (12 anos na fase 5, o 7º ano).
IDADE_ESPERADA = {
    "ate_2024": {0: 7.5, 1: 9.0, 2: 10.5, 3: 12.5, 4: 14.0, 5: 15.0, 6: 16.0, 7: 17.0},
    "desde_2025": {0: 7.5, **{fase: fase + 7.0 for fase in range(1, 11)}},
}

# Na base, o atraso vai de 3 anos adiantado a 5,5 anos atrasado. Uma idade que daria um valor muito
# fora disso para a fase é erro de digitação, e o modelo nunca viu nada parecido.
ATRASO_ACEITO = (-5, 8)

CHAVE = ["id_aluno", "ano"]
COLUNAS = [
    ("id_aluno", "STRING", "Aluno, com o mesmo id da pares_alvo. Junto com o ano, é a chave da tabela"),
    ("ano", "INT", "Entrada do modelo: ano da PEDE de onde saem os valores. Define a escala de fases e a média de comparação"),
    ("idade", "INT", "Entrada do modelo: idade que o aluno completa no ano (ano da PEDE menos ano de nascimento)"),
    ("fase", "INT", "Entrada do modelo: fase do aluno na escala do ano, com 0 para Alfa"),
    ("ida", "DOUBLE", "Entrada do modelo: indicador de desempenho acadêmico, com uma casa. Entra como diferença para a média do ano"),
    ("ieg", "DOUBLE", "Entrada do modelo: indicador de engajamento, com uma casa. Entra como diferença para a média do ano"),
    ("ipv", "DOUBLE", "Entrada do modelo: indicador de ponto de virada, com uma casa. Entra como diferença para a média do ano"),
    ("anos_atraso", "DOUBLE", "Feature: idade do aluno menos a idade esperada para a fase. Negativo é adiantado"),
    ("inde", "DOUBLE", "Referência, fora do modelo: INDE do ano, usado na regra simples"),
    ("pedra", "STRING", "Referência, fora do modelo: pedra do ano"),
    ("genero", "STRING", "Conferência por grupo, fora do modelo"),
    ("tipo_escola", "STRING", "Conferência por grupo, fora do modelo"),
    ("_linha", "INT", "Linha do aluno na aba do ano"),
]
NOMES = [nome for nome, _, _ in COLUNAS]


def escala(ano) -> np.ndarray:
    """Escala de fases que vale em cada ano."""
    return np.where(np.asarray(ano, dtype=float) >= preparacao.ANO_ESCALA_NOVA, "desde_2025", "ate_2024")


def idade_esperada(ano, fase) -> np.ndarray:
    """Idade esperada para a fase, na escala do ano. Fica vazia quando a fase não existe na escala."""
    pares_de_valores = zip(escala(ano), np.asarray(fase, dtype=float))
    return np.array([IDADE_ESPERADA[nome].get(numero, np.nan) for nome, numero in pares_de_valores], dtype=float)


def montar(entradas: pd.DataFrame) -> pd.DataFrame:
    """Os três indicadores arredondados e os anos de atraso de cada linha, como ficam na tabela."""
    saida = entradas[INDICADORES].astype("float64").round(CASAS_DECIMAIS)
    saida["anos_atraso"] = entradas["idade"].to_numpy(dtype=float) - idade_esperada(entradas["ano"], entradas["fase"])
    return saida[FEATURES]


def medias_do_ano(tabela: pd.DataFrame) -> pd.DataFrame:
    """Média de IDA, IEG e IPV em cada ano, com todos os alunos que podem receber previsão.

    Não usa o alvo, e já é conhecida quando a previsão é feita. Fica com uma casa, como os indicadores,
    para as decimais da diferença não indicarem o ano.
    """
    return tabela.groupby("ano")[INDICADORES].mean().round(CASAS_DECIMAIS)


def para_o_modelo(entradas: pd.DataFrame, medias: pd.DataFrame) -> pd.DataFrame:
    """As quatro features como o modelo usa. É o primeiro passo dele, no treino e na previsão.

    A régua de IDA, IEG e IPV muda de um ano para outro. Por isso eles entram em pontos acima ou abaixo
    da média do ano. O atraso já é medido em anos e não precisa disso.
    """
    saida = montar(entradas)
    do_ano = medias.loc[entradas["ano"].astype(int), INDICADORES].to_numpy()
    saida[INDICADORES] = (saida[INDICADORES] - do_ano).round(CASAS_DECIMAIS)
    return saida


def problemas(entradas: pd.DataFrame) -> pd.Series:
    """O que está errado em cada linha, em texto. Vazio quer dizer que a linha pode ir para o modelo."""
    faltam = [nome for nome in ENTRADAS if nome not in entradas.columns]
    if faltam:
        raise ValueError(f"Faltam campos na entrada: {', '.join(faltam)}")

    achados = pd.Series([[] for _ in range(len(entradas))], index=entradas.index, dtype=object)

    def anotar(linhas: pd.Series, texto: str) -> None:
        for lista in achados[linhas.to_numpy()]:
            lista.append(texto)

    valores = {}
    for nome, tipo, minimo, maximo, _ in CONTRATO:
        valor = valores[nome] = pd.to_numeric(entradas[nome], errors="coerce").astype("float64")
        fora = (valor < minimo) | (valor > maximo)
        anotar(valor.isna(), f"{nome} está vazio ou não é um número")
        anotar(fora, f"{nome} precisa ir de {minimo} a {maximo}")
        if tipo == "INT":
            anotar(valor.notna() & ~fora & (valor % 1 != 0), f"{nome} precisa ser um número inteiro")

    na_escala_antiga = valores["ano"].between(config.ANOS[0], preparacao.ANO_ESCALA_NOVA - 1)
    ultima, ultima_nova = max(IDADE_ESPERADA["ate_2024"]), max(IDADE_ESPERADA["desde_2025"])
    anotar(na_escala_antiga & valores["fase"].between(ultima + 1, ultima_nova), f"fase precisa ir de 0 a {ultima} até 2024")
    # Só compara a idade com a fase quando o resto da linha está certo
    atraso = (valores["idade"] - idade_esperada(valores["ano"], valores["fase"])).where(achados.str.len() == 0)
    anotar((atraso < ATRASO_ACEITO[0]) | (atraso > ATRASO_ACEITO[1]), "idade e fase não combinam")
    return achados.str.join("; ")


def tabela(prepared: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por aluno e ano, para todos que podem receber previsão, inclusive os do último ano.

    Sai direto da prepared, e não da pares_alvo, para nenhuma coluna do ano seguinte passar por aqui.

    A idade da planilha é a que o aluno completa no ano em 2022 e a que ele tinha perto de novembro nos
    outros anos. O ano de nascimento dá a mesma conta para os quatro.
    """
    base = prepared.assign(id_aluno=pares.identificar_alunos(prepared), idade=prepared["ano"] - prepared["ano_nascimento"])
    base = base[pares.populacao(base)]
    unicos = pd.concat([pares.um_registro_por_aluno(do_ano) for _, do_ano in base.groupby("ano")], ignore_index=True)
    return unicos.drop(columns=INDICADORES).join(montar(unicos))[NOMES]


def juntar_aos_pares(pares_alvo: pd.DataFrame, tabela_de_features: pd.DataFrame) -> pd.DataFrame:
    """Os pares com as entradas e as features da tabela no lugar das colunas originais do ano de origem.

    As linhas saem sempre na mesma ordem. A divisão sorteada depende dela, e o Spark não garante a ordem
    em que devolve a tabela.
    """
    trocadas = [nome for nome in dict.fromkeys(ENTRADAS + FEATURES) if nome not in CHAVE]
    restante = pares_alvo.drop(columns=trocadas, errors="ignore")
    juntos = restante.merge(tabela_de_features[CHAVE + trocadas], on=CHAVE, how="left", validate="one_to_one")
    return juntos.sort_values(CHAVE, ignore_index=True)


def _linhas_diferentes(esperada: pd.DataFrame, obtida: pd.DataFrame, colunas: list[str]) -> int:
    """Linhas de uma tabela que faltam na outra ou têm algum valor diferente."""
    juntas = esperada[CHAVE + colunas].merge(obtida[CHAVE + colunas], on=CHAVE, how="outer", suffixes=("", "_2"), indicator=True)
    diferente = juntas["_merge"] != "both"
    for coluna in colunas:
        antes, depois = juntas[coluna], juntas[f"{coluna}_2"]
        diferente |= ~((antes == depois).fillna(False).astype(bool) | (antes.isna() & depois.isna()))
    return int(diferente.sum())


def conferir(features: pd.DataFrame, prepared: pd.DataFrame, pares_alvo: pd.DataFrame) -> dict[str, int]:
    """Conta os problemas em cada conferência. Todas precisam dar zero antes da gravação."""
    # Refaz cada ano como se os anos seguintes ainda não existissem
    sem_futuro = []
    for ano in sorted(features["ano"].unique()):
        ate_o_ano = tabela(prepared[prepared["ano"] <= ano])
        sem_futuro.append(ate_o_ano[ate_o_ano["ano"] == ano])
    # Calcula um aluno por vez, como o endpoint faz
    sozinhos = pd.concat([montar(features.iloc[[i]]) for i in range(len(features))])
    sozinhos = features[CHAVE].join(sozinhos)

    valores = [nome for nome in NOMES if nome not in CHAVE]
    na_tabela = features.merge(pares_alvo[CHAVE], on=CHAVE)
    return {
        "aluno repetido no mesmo ano": int(features.duplicated(CHAVE).sum()),
        "linha fora do contrato de entrada": int((problemas(features) != "").sum()),
        "feature sem valor": int(features[FEATURES].isna().any(axis=1).sum()),
        "coluna do ano seguinte na tabela": len(set(features.columns) & set(pares.COLUNAS_DESTINO)),
        "linha que muda quando os anos seguintes são apagados": _linhas_diferentes(features, pd.concat(sem_futuro), valores),
        "linha que muda quando o aluno é calculado sozinho": _linhas_diferentes(features, sozinhos, FEATURES),
        "par de treino ou teste sem a linha de origem": _linhas_diferentes(pares_alvo, na_tabela, ["fase", "inde", "pedra"]),
    }
