"""Baselines, modelos candidatos, busca dos hiperparâmetros e escolha. Usa só os pares de treino.

A regra de escolha está em `escolher`, e as justificativas, em docs/treino.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import avaliacao, config
from .modelo import RiscoPeloINDE

TAXA = "taxa_do_treino"
REGRA = "regra_do_inde"
DIVISOES = ("por_aluno", "ano_seguinte")


@dataclass(frozen=True)
class Candidato:
    nome: str
    titulo: str
    criar: Callable
    grade: dict[str, list]
    aprende: str = "alvo"  # coluna dos pares usada como resposta no treino

    def combinacoes(self) -> list[dict]:
        return list(ParameterGrid(self.grade))


def _logistica(C, class_weight):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight=class_weight))


def _floresta(max_depth, min_samples_leaf):
    return RandomForestClassifier(
        n_estimators=300, max_features=2, max_depth=max_depth, min_samples_leaf=min_samples_leaf, n_jobs=-1, random_state=config.SEMENTE,
    )


def _boosting(max_depth, n_estimators):
    return GradientBoostingClassifier(
        learning_rate=0.05, min_samples_leaf=20, max_depth=max_depth, n_estimators=n_estimators, random_state=config.SEMENTE,
    )


def _rede(neuronios, alpha):
    rede = MLPClassifier((neuronios,), alpha=alpha, solver="lbfgs", max_iter=2000, random_state=config.SEMENTE)
    return make_pipeline(StandardScaler(), rede)


# Do mais simples para o mais complexo. Quando há empate, fica o primeiro.
CANDIDATOS = [
    Candidato("regressao_logistica", "Regressão logística", _logistica, {"C": [0.03, 0.1, 0.3, 1.0, 3.0], "class_weight": [None, "balanced"]}),
    Candidato("regressao_do_inde", "Regressão do INDE", RiscoPeloINDE, {"alpha": [1.0, 10.0, 100.0]}, aprende="inde_destino"),
    Candidato("floresta_aleatoria", "Floresta aleatória", _floresta, {"max_depth": [3, 5], "min_samples_leaf": [5, 20, 40]}),
    Candidato("gradient_boosting", "Gradient boosting", _boosting, {"max_depth": [1, 2, 3], "n_estimators": [50, 100, 150]}),
    Candidato("rede_neural", "Rede neural", _rede, {"neuronios": [4, 8, 16], "alpha": [1.0, 10.0, 30.0]}),
]
TITULOS = {TAXA: "Mesma chance para todos", REGRA: "Regra simples (menor INDE)", **{c.nome: c.titulo for c in CANDIDATOS}}


@dataclass(frozen=True)
class Comparacao:
    modelos: pd.DataFrame  # uma linha por baseline e por candidato, com a melhor combinação de cada um
    busca: pd.DataFrame  # todas as combinações testadas
    previsoes: dict[str, avaliacao.Previsoes]
    parametros: dict[str, dict]


def media_das_validacoes(medidas) -> float:
    """PR-AUC média das duas validações, usada para escolher a combinação de cada candidato."""
    return float(np.mean([medidas[f"pr_auc_{divisao}"] for divisao in DIVISOES]))


def comparar(
    X: pd.DataFrame, pares: pd.DataFrame, candidatos: list[Candidato] = CANDIDATOS, repeticoes: int = avaliacao.REPETICOES,
) -> Comparacao:
    """Passa os baselines e todas as combinações dos candidatos pelas duas validações."""
    previsoes = {
        TAXA: avaliacao.prever(lambda: DummyClassifier(strategy="prior"), X, pares, repeticoes),
        REGRA: avaliacao.prever_com_a_regra_simples(pares),
    }
    medidas = {nome: avaliacao.medir(p, pares) for nome, p in previsoes.items()}
    # Com a mesma chance para todos não existe uma ordem, então a lista seria um sorteio
    medidas[TAXA] = {nome: valor for nome, valor in medidas[TAXA].items() if nome.startswith(("pr_auc", "brier", "risco"))}
    parametros: dict[str, dict] = {TAXA: {}, REGRA: {}}

    busca = []
    for candidato in candidatos:
        for combinacao in candidato.combinacoes():
            previsto = avaliacao.prever(lambda: candidato.criar(**combinacao), X, pares, repeticoes, candidato.aprende)
            medido = avaliacao.medir(previsto, pares)
            nota = media_das_validacoes(medido)
            busca.append({"modelo": candidato.nome, "parametros": str(combinacao), "media_pr_auc": nota, **medido})
            if candidato.nome not in medidas or nota > media_das_validacoes(medidas[candidato.nome]):
                previsoes[candidato.nome], medidas[candidato.nome], parametros[candidato.nome] = previsto, medido, combinacao
    return Comparacao(_com_margem_de_erro(previsoes, medidas, pares), pd.DataFrame(busca), previsoes, parametros)


def _com_margem_de_erro(previsoes: dict, medidas: dict, pares: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por modelo, com o intervalo de 95% da PR-AUC, do ganho sobre a regra e da distância para o melhor."""
    pesos = avaliacao.sortear_alunos(pares)
    sorteadas = {nome: avaliacao.pr_auc_nas_reamostras(p, pares, pesos) for nome, p in previsoes.items()}
    melhor = max((nome for nome in previsoes if nome not in (TAXA, REGRA)), key=lambda nome: media_das_validacoes(medidas[nome]))
    linhas = []
    for nome in previsoes:
        linha = {"modelo": nome, "papel": "baseline" if nome in (TAXA, REGRA) else "candidato", **medidas[nome]}
        linha["media_pr_auc"] = media_das_validacoes(medidas[nome])
        for divisao in DIVISOES:
            medida = f"pr_auc_{divisao}"
            linha[f"{medida}_de"], linha[f"{medida}_ate"] = avaliacao.intervalo(sorteadas[nome][medida])
            for coluna, outro in (("ganho", REGRA), ("distancia", melhor)):
                diferenca = f"{coluna}_{divisao}"
                linha[diferenca] = medidas[nome][medida] - medidas[outro][medida]
                linha[f"{diferenca}_de"], linha[f"{diferenca}_ate"] = avaliacao.intervalo(sorteadas[nome][medida] - sorteadas[outro][medida])
        linhas.append(linha)
    return pd.DataFrame(linhas)


def escolher(modelos: pd.DataFrame) -> str:
    """O candidato mais simples entre os que ganham da regra simples e empatam com o melhor.

    Dois modelos empatam quando o intervalo da diferença passa por zero nas duas validações. Com 126
    casos, escolher sempre o maior número seria escolher o acaso, e o modelo simples é mais fácil de
    explicar e de manter.
    """
    candidatos = modelos[modelos["papel"] == "candidato"]
    ganham = candidatos[(candidatos[[f"ganho_{d}" for d in DIVISOES]] > 0).all(axis=1)]
    empatam = ganham[(ganham[[f"distancia_{d}_ate" for d in DIVISOES]] >= 0).all(axis=1)]
    if empatam.empty:
        raise RuntimeError("Nenhum candidato ganhou da regra simples nas duas validações")
    return str(empatam["modelo"].iloc[0])


def treinar(nome: str, parametros: dict, X: pd.DataFrame, pares: pd.DataFrame):
    """O candidato treinado com todos os pares de treino."""
    candidato = next(c for c in CANDIDATOS if c.nome == nome)
    return candidato.criar(**parametros).fit(X, pares[candidato.aprende].to_numpy())
