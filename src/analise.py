"""Estatística da análise exploratória: taxas, testes de hipótese, mudança entre anos e perfis de alunos."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .preparacao import INDICADORES

PEDRAS = ["Quartzo", "Ágata", "Ametista", "Topázio"]

# Indicadores presentes nos dois anos de treino (o IPP não existe na aba de 2022)
INDICADORES_DOS_PERFIS = ["ida", "ieg", "ipv", "ian", "iaa", "ips"]
PERFIL_BAIXO = "Desempenho e engajamento baixos"
PERFIL_ATRASADO = "Indicadores bons, atrás da fase ideal"
PERFIL_ADEQUADO = "Indicadores bons, na fase ideal"


def intervalo_wilson(positivos: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de confiança de 95% para uma proporção; funciona bem em grupos pequenos."""
    if total == 0:
        return float("nan"), float("nan")
    p = positivos / total
    centro = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    margem = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return max(0.0, centro - margem), min(1.0, centro + margem)


def ajuste_holm(p_valores) -> np.ndarray:
    """Corrige os p-valores quando vários testes são feitos juntos (método de Holm)."""
    p = np.asarray(p_valores, dtype=float)
    ordem = np.argsort(p)
    ajustados = np.maximum.accumulate(p[ordem] * (len(p) - np.arange(len(p))))
    saida = np.empty(len(p))
    saida[ordem] = np.minimum(ajustados, 1.0)
    return saida


def taxa_por_grupo(df: pd.DataFrame, grupo: str, alvo: str = "alvo") -> pd.DataFrame:
    """Taxa do alvo em cada grupo, com intervalo de confiança."""
    tabela = df.groupby(grupo, observed=True)[alvo].agg(alunos="size", casos="sum").reset_index()
    tabela["casos"] = tabela["casos"].astype(int)
    tabela["taxa"] = tabela["casos"] / tabela["alunos"]
    limites = [intervalo_wilson(c, n) for c, n in zip(tabela["casos"], tabela["alunos"])]
    tabela["ic_inferior"], tabela["ic_superior"] = zip(*limites)
    return tabela


def com_grupos(pares: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta colunas com os grupos comparados na análise, com rótulos para leitura."""
    df = pares.copy()
    df["Gênero"] = df["genero"].map({"F": "Meninas", "M": "Meninos"})
    df["Escola"] = df["tipo_escola"].map({"publica": "Pública", "privada": "Privada"})
    novo = df["ano_ingresso"] == df["ano"]
    df["Tempo no programa"] = np.where(novo.fillna(False), "Entrou no ano", "Já estava")
    defasagem = df["defasagem"].astype(float)
    df["Defasagem"] = pd.Categorical(
        np.select([defasagem <= -2, defasagem == -1], ["2 anos ou mais atrás", "1 ano atrás"], "Na fase ideal ou à frente"),
        ["2 anos ou mais atrás", "1 ano atrás", "Na fase ideal ou à frente"], ordered=True,
    )
    fases = ["Alfa", "Fase 1", "Fase 2", "Fase 3", "Fase 4", "Fase 5 a 7"]
    df["Fase"] = pd.Categorical(df["fase"].astype(int).clip(upper=5).map(dict(enumerate(fases))), fases, ordered=True)
    return df


def separacao_dos_indicadores(pares: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    """Quanto cada indicador separa quem chega a Quartzo de quem não chega, em cada ano de origem.

    A AUC é a chance de um aluno que chega a Quartzo ter valor menor que o de um aluno que não
    chega: 0,5 é acaso e 1 é separação perfeita. O p-valor é do teste de Mann-Whitney. Os testes
    são feitos por ano porque o mesmo aluno pode aparecer nos dois anos.
    """
    linhas = []
    for ano, grupo in pares.groupby("ano"):
        for coluna in colunas:
            valores = grupo[coluna].astype(float)
            quartzo = valores[(grupo["alvo"] == 1) & valores.notna()]
            outros = valores[(grupo["alvo"] == 0) & valores.notna()]
            if len(quartzo) < 10 or len(outros) < 10:
                continue
            teste = stats.mannwhitneyu(outros, quartzo, alternative="two-sided")
            linhas.append({
                "ano": int(ano), "indicador": coluna, "alunos": len(quartzo) + len(outros),
                "mediana_quartzo": quartzo.median(), "mediana_outros": outros.median(),
                "auc": teste.statistic / (len(quartzo) * len(outros)), "p_valor": teste.pvalue,
            })
    tabela = pd.DataFrame(linhas)
    tabela["p_ajustado"] = ajuste_holm(tabela["p_valor"])
    return tabela


def associacao_com_o_alvo(df: pd.DataFrame, grupos: list[str]) -> pd.DataFrame:
    """Teste de independência entre cada grupo e o alvo, por ano de origem.

    Usa o qui-quadrado; em tabela 2x2 com contagem esperada menor que 5, usa o teste exato de
    Fisher. O V de Cramér mede a força da associação (0 é nenhuma).
    """
    linhas = []
    for ano, dados in df.groupby("ano"):
        for grupo in grupos:
            tabela = pd.crosstab(dados[grupo], dados["alvo"])
            qui2, p, gl, esperado = stats.chi2_contingency(tabela, correction=False)
            teste = "qui-quadrado"
            if tabela.shape == (2, 2) and esperado.min() < 5:
                teste, p = "Fisher", stats.fisher_exact(tabela)[1]
            forca = np.sqrt(qui2 / (tabela.to_numpy().sum() * (min(tabela.shape) - 1)))
            linhas.append({"ano": int(ano), "grupo": grupo, "teste": teste, "gl": int(gl), "p_valor": p, "v_de_cramer": forca})
    saida = pd.DataFrame(linhas)
    saida["p_ajustado"] = ajuste_holm(saida["p_valor"])
    return saida


def psi(referencia, atual, faixas: int = 10, casas: int = 1) -> float:
    """Índice de estabilidade populacional entre duas amostras do mesmo indicador.

    As faixas são os decis da referência. Leitura usual: até 0,1 é estável, de 0,1 a 0,25 pede
    atenção e acima de 0,25 a distribuição mudou. Os valores são arredondados antes, porque a
    mesma nota vem com casas decimais diferentes em cada ano (7,5 em 2022, 7,52 em 2023 e 7,51
    em 2024) e isso contaria como mudança.
    """
    referencia = pd.Series(referencia, dtype="float64").dropna().round(casas)
    atual = pd.Series(atual, dtype="float64").dropna().round(casas)
    limites = np.unique(np.quantile(referencia, np.linspace(0, 1, faixas + 1)[1:-1]))
    contar = lambda valores: np.bincount(np.searchsorted(limites, valores, side="left"), minlength=len(limites) + 1)
    # Meia contagem por faixa evita divisão por zero em faixa vazia
    p = (contar(referencia) + 0.5) / (len(referencia) + 0.5 * (len(limites) + 1))
    q = (contar(atual) + 0.5) / (len(atual) + 0.5 * (len(limites) + 1))
    return float(((q - p) * np.log(q / p)).sum())


def saida_por_pedra(prepared_com_id: pd.DataFrame) -> pd.DataFrame:
    """Alunos com INDE que não aparecem na aba do ano seguinte, por pedra e ano."""
    linhas = []
    for ano in config.ANOS[:-1]:
        origem = prepared_com_id[(prepared_com_id["ano"] == ano) & prepared_com_id["inde"].notna()]
        seguinte = set(prepared_com_id.loc[prepared_com_id["ano"] == ano + 1, "id_aluno"])
        saiu = ~origem["id_aluno"].isin(seguinte)
        for pedra in PEDRAS:
            da_pedra = origem["pedra"] == pedra
            linhas.append({"ano": ano, "pedra": pedra, "alunos": int(da_pedra.sum()), "sairam": int((da_pedra & saiu).sum())})
    tabela = pd.DataFrame(linhas)
    tabela["taxa"] = tabela["sairam"] / tabela["alunos"]
    return tabela


def transicao_de_pedras(pares: pd.DataFrame) -> pd.DataFrame:
    """Quantos alunos saem de cada pedra (linha) para cada pedra no ano seguinte (coluna)."""
    return pd.crosstab(pares["pedra"], pares["pedra_destino"]).reindex(index=PEDRAS, columns=PEDRAS, fill_value=0)


def regressao_do_inde(pares: pd.DataFrame) -> dict:
    """Regressão linear simples do INDE do ano seguinte sobre o INDE do ano."""
    ajuste = stats.linregress(pares["inde"], pares["inde_destino"])
    residuo = pares["inde_destino"] - (ajuste.intercept + ajuste.slope * pares["inde"])
    return {
        "inclinacao": float(ajuste.slope), "intercepto": float(ajuste.intercept),
        "r2": float(ajuste.rvalue**2), "desvio_do_residuo": float(residuo.std(ddof=2)),
    }


def posicao_no_ano(df: pd.DataFrame, colunas: list[str]) -> pd.DataFrame:
    """Posição de cada aluno no próprio ano, de 0 a 1. Compara anos em que a escala do indicador mudou."""
    return df.groupby("ano")[colunas].rank(pct=True)


def _agrupar(posicao: pd.DataFrame, grupos: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    padronizada = StandardScaler().fit_transform(posicao)
    return KMeans(grupos, n_init=20, random_state=config.SEMENTE).fit_predict(padronizada), padronizada


def silhueta_por_numero_de_grupos(pares: pd.DataFrame, opcoes=range(2, 7)) -> pd.DataFrame:
    """Silhueta média do k-means para cada número de grupos: perto de 1 os grupos são bem separados, perto de 0 se misturam."""
    from sklearn.metrics import silhouette_score

    posicao = posicao_no_ano(pares, INDICADORES_DOS_PERFIS)
    linhas = []
    for grupos in opcoes:
        rotulos, padronizada = _agrupar(posicao, grupos)
        linhas.append({"grupos": grupos, "silhueta": float(silhouette_score(padronizada, rotulos)), "menor_grupo": int(np.bincount(rotulos).min())})
    return pd.DataFrame(linhas)


def perfis_de_alunos(pares: pd.DataFrame) -> pd.Series:
    """Agrupa os alunos em três perfis (k-means sobre a posição no ano) e dá nome a eles."""
    posicao = posicao_no_ano(pares, INDICADORES_DOS_PERFIS)
    rotulos, _ = _agrupar(posicao, 3)
    medias = posicao.groupby(rotulos).mean()
    baixo = medias[["ida", "ieg", "ipv"]].mean(axis=1).idxmin()
    adequado = medias["ian"].drop(baixo).idxmax()
    nomes = {baixo: PERFIL_BAIXO, adequado: PERFIL_ADEQUADO}
    return pd.Series([nomes.get(r, PERFIL_ATRASADO) for r in rotulos], index=pares.index, name="perfil")


def resumo_dos_perfis(pares: pd.DataFrame, perfil: pd.Series) -> pd.DataFrame:
    """Posição média de cada perfil nos indicadores, tamanho e taxa de Quartzo no ano seguinte."""
    posicao = posicao_no_ano(pares, INDICADORES_DOS_PERFIS)
    tabela = posicao.groupby(perfil).mean()
    tabela["alunos"] = perfil.value_counts()
    tabela["casos"] = pares["alvo"].astype(int).groupby(perfil).sum()
    tabela["taxa"] = tabela["casos"] / tabela["alunos"]
    tabela["parte_dos_casos"] = tabela["casos"] / tabela["casos"].sum()
    return tabela.loc[[n for n in (PERFIL_BAIXO, PERFIL_ATRASADO, PERFIL_ADEQUADO) if n in tabela.index]]


def indicadores_por_ano(prepared: pd.DataFrame, colunas: list[str] | None = None) -> pd.DataFrame:
    """Mediana, parte de zeros e PSI de cada indicador por ano, entre os alunos com INDE.

    O PSI compara cada ano com o primeiro ano em que o indicador existe.
    """
    colunas = colunas or INDICADORES + ["inde"]
    com_inde = prepared[prepared["inde"].notna()]
    linhas = []
    for coluna in colunas:
        primeiro = None
        for ano, grupo in com_inde.groupby("ano"):
            valores = grupo[coluna].dropna()
            if valores.empty:
                continue
            linhas.append({
                "indicador": coluna, "ano": int(ano), "mediana": float(valores.median()), "zeros": float((valores == 0).mean()),
                "psi": float("nan") if primeiro is None else psi(primeiro, valores),
            })
            primeiro = valores if primeiro is None else primeiro
    return pd.DataFrame(linhas)
