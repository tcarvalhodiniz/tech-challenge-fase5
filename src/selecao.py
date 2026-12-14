"""Testes que levaram às quatro features do modelo. Usam só os pares de treino.

Cada teste passa pelas duas validações com dois modelos simples, um linear e um de árvores, para a
escolha não depender do tipo de modelo. O modelo final é escolhido depois, no treino.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import analise, avaliacao, config, validacao
from .features import FEATURES, INDICADORES, montar, para_o_modelo

REGRA_SIMPLES = "Regra simples: menor INDE"
ESCOLHIDO = "IDA, IEG, IPV e anos de atraso"
CONJUNTOS = {
    "Só IDA, IEG e IPV": INDICADORES,
    "IDA, IEG, IPV e defasagem da planilha": INDICADORES + ["defasagem"],
    ESCOLHIDO: FEATURES,
    "+ fase": FEATURES + ["fase"],
    "+ notas de matemática e português": FEATURES + ["nota_mat", "nota_por"],
    "+ IAA": FEATURES + ["iaa_respondido", "iaa_sem_resposta"],
    "+ tempo no programa": FEATURES + ["tempo_no_programa"],
    "+ INDE": FEATURES + ["inde"],
    "+ IPS": FEATURES + ["ips"],
    "+ IPS pela posição no ano": FEATURES + ["ips_posicao"],
    "+ gênero e tipo de escola": FEATURES + ["menina", "escola_privada"],
}

MEDIDAS = ["pr_auc_por_aluno", "recall_por_aluno", "pr_auc_ano_seguinte", "recall_ano_seguinte"]

# Acima destes limites, a coluna sozinha entrega a resposta ou o ano de origem, e não pode ser feature
LIMITE_DO_ALVO = 0.95
LIMITE_DO_ANO = 0.90


def candidatas(pares: pd.DataFrame, medias: pd.DataFrame) -> pd.DataFrame:
    """As quatro features e as outras colunas testadas, todas do ano de origem.

    Recebe os pares já com as entradas (features.juntar_aos_pares). As outras notas e indicadores também
    entram como diferença para a média do ano, para a comparação ser justa com eles.
    """
    def diferenca(valores: pd.Series) -> pd.Series:
        return valores - valores.groupby(pares["ano"]).transform("mean")

    X = para_o_modelo(pares, medias)
    for coluna in ("defasagem", "fase"):
        X[coluna] = pares[coluna].astype("float64")
    for coluna in ("nota_mat", "nota_por", "inde", "ips"):
        X[coluna] = diferenca(pares[coluna].astype("float64"))
    iaa = pares["iaa"].astype("float64")
    X["iaa_respondido"] = diferenca(iaa.where(iaa > 0))  # IAA zero é de quem não respondeu
    X["iaa_sem_resposta"] = (iaa == 0).astype(float)
    # O ano de ingresso foi cortado em 2021 na aba de 2024, então só dá para comparar até 3 anos
    X["tempo_no_programa"] = (pares["ano"] - pares["ano_ingresso"]).clip(upper=3).astype("float64")
    X["ips_posicao"] = analise.posicao_no_ano(pares, ["ips"])["ips"]
    X["menina"] = (pares["genero"] == "F").astype(float)
    X["escola_privada"] = (pares["tipo_escola"] == "privada").astype(float)
    return X


def _modelos() -> dict:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "logistica": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3)),
        # Cada árvore usa todas as linhas. Com sorteio de linhas, só a ordem da tabela já mudava a PR-AUC em 0,01
        "arvores": lambda: make_pipeline(SimpleImputer(strategy="median"), GradientBoostingClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.05, min_samples_leaf=20, random_state=config.SEMENTE)),
    }


def comparar_formas(pares: pd.DataFrame, medias: pd.DataFrame, repeticoes: int = avaliacao.REPETICOES) -> pd.DataFrame:
    """Os dois modelos com o valor original dos indicadores e com a diferença para a média do ano.

    O risco médio previsto para o ano seguinte deveria ficar perto da taxa observada. Quando a régua
    muda e o modelo não sabe, ele erra o nível do risco da turma inteira.
    """
    parte = validacao.temporal(pares)[1]
    linhas = []
    for forma, X in {"valor do ano": montar(pares), "diferença para a média do ano": para_o_modelo(pares, medias)}.items():
        for modelo, criar in _modelos().items():
            medidas = avaliacao.medir(avaliacao.prever(criar, X, pares, repeticoes), pares)
            linhas.append({
                "forma": forma, "modelo": modelo,
                **{nome: medidas[nome] for nome in ("pr_auc_por_aluno", "pr_auc_ano_seguinte", "brier_por_aluno", "brier_ano_seguinte", "risco_medio_ano_seguinte")},
                "taxa_observada_ano_seguinte": float(pares["alvo"].iloc[parte].mean()),
            })
    return pd.DataFrame(linhas)


def comparar(
    pares: pd.DataFrame, medias: pd.DataFrame, conjuntos: dict[str, list[str]] = CONJUNTOS, repeticoes: int = avaliacao.REPETICOES,
) -> pd.DataFrame:
    """Desempenho médio dos dois modelos com cada conjunto de colunas, com a regra simples na primeira linha.

    As colunas `dif_` trazem a diferença para o conjunto escolhido e o intervalo de 95% dela. Se o
    intervalo passa por zero, a diferença pode ser acaso.
    """
    X = candidatas(pares, medias)
    previsoes = {REGRA_SIMPLES: [avaliacao.prever_com_a_regra_simples(pares)]}
    for nome, colunas in conjuntos.items():
        previsoes[nome] = [avaliacao.prever(criar, X[colunas], pares, repeticoes) for criar in _modelos().values()]

    pesos = avaliacao.sortear_alunos(pares)
    variacao = {
        nome: sum(pd.DataFrame(avaliacao.pr_auc_nas_reamostras(p, pares, pesos)) for p in lista) / len(lista)
        for nome, lista in previsoes.items()
    }
    medidas = {nome: pd.DataFrame([avaliacao.medir(p, pares) for p in lista]).mean() for nome, lista in previsoes.items()}
    linhas = []
    for nome in previsoes:
        linha = {"conjunto": nome, "colunas": len(conjuntos.get(nome, [])), **medidas[nome][MEDIDAS]}
        for divisao in ("por_aluno", "ano_seguinte"):
            medida = f"pr_auc_{divisao}"
            linha[f"dif_{divisao}"] = medidas[nome][medida] - medidas[ESCOLHIDO][medida]
            sorteadas = variacao[nome][medida] - variacao[ESCOLHIDO][medida]
            linha[f"dif_{divisao}_de"], linha[f"dif_{divisao}_ate"] = avaliacao.intervalo(sorteadas)
        linhas.append(linha)
    return pd.DataFrame(linhas)


def auc_do_ano(valores, pares: pd.DataFrame) -> float:
    """Quanto uma coluna sozinha entrega o ano de origem: 0,5 não entrega nada e 1 entrega sempre.

    Uma árvore pequena procura valores típicos de cada ano, em validação cruzada por aluno. Uma coluna
    assim deixa o modelo decorar a taxa de Quartzo de cada ano, o que não serve para um ano novo.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.tree import DecisionTreeClassifier

    valores = pd.Series(np.asarray(valores, dtype=float))
    X = valores.fillna(valores.median()).to_numpy().reshape(-1, 1)
    ultimo_ano = (pares["ano"] == max(config.ANOS_TREINO)).to_numpy()
    previsto = np.empty(len(pares))
    for treino, parte in validacao.por_aluno(pares):
        arvore = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=config.SEMENTE)
        previsto[parte] = arvore.fit(X[treino], ultimo_ano[treino]).predict_proba(X[parte])[:, 1]
    return float(roc_auc_score(ultimo_ano, previsto))


def sinais_de_vazamento(pares: pd.DataFrame, medias: pd.DataFrame) -> pd.DataFrame:
    """Para cada coluna testada, quanto ela sozinha separa o alvo e quanto entrega o ano de origem."""
    from sklearn.metrics import roc_auc_score

    X, alvo = candidatas(pares, medias), pares["alvo"].to_numpy(dtype=int)
    linhas = []
    for coluna in X.columns:
        valores = X[coluna].fillna(X[coluna].median())
        do_alvo = roc_auc_score(alvo, valores)
        linhas.append({
            "coluna": coluna, "no_modelo": coluna in FEATURES,
            "auc_do_alvo": float(max(do_alvo, 1 - do_alvo)), "auc_do_ano": auc_do_ano(valores, pares),
        })
    return pd.DataFrame(linhas).sort_values("auc_do_ano", ascending=False, ignore_index=True)


def conferir(sinais: pd.DataFrame) -> dict[str, int]:
    """Conta as features do modelo acima dos limites. As duas contagens precisam dar zero."""
    do_modelo = sinais[sinais["no_modelo"]]
    return {
        "feature que sozinha entrega o alvo": int((do_modelo["auc_do_alvo"] > LIMITE_DO_ALVO).sum()),
        "feature que sozinha entrega o ano": int((do_modelo["auc_do_ano"] > LIMITE_DO_ANO).sum()),
    }
