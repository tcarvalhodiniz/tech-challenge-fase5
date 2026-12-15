"""Gráficos do treino e do quality gate: ganho de cada modelo, tamanho da lista, calibração e peso das features.

Recebem as tabelas de src/treino.py e src/diagnostico.py. Os números dos títulos saem delas. Os dois que
também são usados no teste recebem o texto que diz de onde vêm os pares.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .graficos import AZUL, EIXO, FUNDO, GRADE, TINTA, TINTA_2, aplicar_fonte, linha_de_referencia, nova_figura, pct
from .treino import DIVISOES, REGRA, TITULOS

CINZA_PONTO = "#8f8f8f"


def numero(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def ganho_sobre_a_regra(modelos: pd.DataFrame, escolhido: str):
    """Quanto cada candidato melhora a PR-AUC da regra simples nas duas validações, com o intervalo de 95%."""
    tabela = modelos[modelos["papel"] == "candidato"].set_index("modelo")
    sempre_ganha = (tabela.loc[escolhido, [f"ganho_{d}_de" for d in DIVISOES]] > 0).all()
    fig, eixos = nova_figura(
        9, 3.6, f"{TITULOS[escolhido]} ganha da regra simples nas duas validações" + (", fora da margem de erro" if sempre_ganha else ""),
        "Ganho de PR-AUC sobre ordenar os alunos pelo INDE, nos pares de treino. Linha: intervalo de 95%.", 1, 2,
        sharex=True, sharey=True, esquerda=1.75, folga=0.55, base=0.45,
    )
    y = np.arange(len(tabela))[::-1]
    for eixo, divisao, titulo in zip(eixos[0], DIVISOES, ("Alunos que o modelo não viu", "Ano seguinte (treina em 2022, avalia em 2023)")):
        ganho = f"ganho_{divisao}"
        for posicao, (nome, linha) in zip(y, tabela.iterrows()):
            cor = AZUL if nome == escolhido else CINZA_PONTO
            eixo.plot([linha[f"{ganho}_de"], linha[f"{ganho}_ate"]], [posicao, posicao], color=cor, linewidth=2, solid_capstyle="round", zorder=2)
            eixo.scatter(linha[ganho], posicao, s=64, color=cor, edgecolor=FUNDO, linewidth=1.5, zorder=3)
            eixo.annotate(f"{linha[ganho]:+.2f}".replace(".", ","), (linha[ganho], posicao), xytext=(0, 7), textcoords="offset points",
                          ha="center", fontsize=9.5, color=TINTA if nome == escolhido else TINTA_2)
        linha_de_referencia(eixo, 0, "", xy=(0, 0))
        eixo.set_title(titulo, fontsize=10, color=TINTA, pad=8, loc="left")
        eixo.grid(axis="x", color=GRADE, linewidth=0.8)
        eixo.set_xlim(-0.06, 0.23)
        eixo.set_xticks([0, 0.1, 0.2], ["0", "+0,1", "+0,2"])
        eixo.set_ylim(-0.5, len(y) - 0.35)
    eixos[0, 0].set_yticks(y, [TITULOS[nome] for nome in tabela.index], color=TINTA, fontsize=10)
    fig.subplots_adjust(wspace=0.1)
    aplicar_fonte(fig)
    return fig


def tamanho_da_lista(tamanhos: pd.DataFrame, origem: str = "Pares de treino, com previsões para alunos que o modelo não viu"):
    """Parte dos casos que a lista pega, conforme o tamanho dela, com o modelo e com a regra simples."""
    na_lista = tamanhos[np.isclose(tamanhos["tamanho"], config.FRACAO_LISTA)].iloc[0]
    fig, eixos = nova_figura(
        8, 4.4, f"Com {pct(config.FRACAO_LISTA)} dos alunos, a lista do modelo pega {pct(na_lista['recall'])} dos casos de Quartzo",
        f"{origem}. A regra simples pega {pct(na_lista['recall_da_regra'])}.", folga=0.5,
    )
    eixo = eixos[0, 0]
    for coluna, cor, rotulo in (("recall_da_regra", CINZA_PONTO, TITULOS[REGRA]), ("recall", AZUL, "Modelo")):
        eixo.plot(tamanhos["tamanho"], tamanhos[coluna], color=cor, linewidth=2, label=rotulo, solid_capstyle="round", zorder=3)
        eixo.scatter(config.FRACAO_LISTA, na_lista[coluna], s=64, color=cor, edgecolor=FUNDO, linewidth=1.5, zorder=4)
    linha_de_referencia(eixo, config.FRACAO_LISTA, "Tamanho usado", xy=(config.FRACAO_LISTA, 0.03), xytext=(6, 0), textcoords="offset points", va="bottom")
    eixo.set_xlim(tamanhos["tamanho"].min(), tamanhos["tamanho"].max())
    eixo.set_ylim(0, 1)
    eixo.set_xticks(np.arange(0.1, 0.51, 0.1), [pct(v) for v in np.arange(0.1, 0.51, 0.1)])
    eixo.set_yticks(np.arange(0, 1.01, 0.25), [pct(v) for v in np.arange(0, 1.01, 0.25)])
    eixo.grid(axis="y", color=GRADE, linewidth=0.8)
    eixo.set_xlabel("Parte dos alunos na lista", fontsize=10, color=TINTA_2)
    eixo.set_ylabel("Casos que a lista pega", fontsize=10, color=TINTA_2)
    eixo.legend(*[lista[::-1] for lista in eixo.get_legend_handles_labels()], loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2,
                frameon=False, fontsize=9.5, labelcolor=TINTA, borderaxespad=0.2)
    aplicar_fonte(fig)
    return fig


def calibracao(tabela: pd.DataFrame, origem: str = "Previsões para alunos que o modelo não viu"):
    """Risco previsto e taxa observada em grupos de alunos, do menor para o maior risco."""
    maior = tabela.iloc[-1]
    limite = max(0.6, np.ceil(tabela["observado_ate"].max() * 10) / 10)
    fig, eixos = nova_figura(
        8, 3.9, f"Entre os 10% de maior risco, o modelo previa {pct(maior['previsto'])} e {pct(maior['observado'])} chegaram a Quartzo",
        f"{origem}, do menor para o maior risco. Linha: intervalo de 95%.",
        esquerda=2.2, folga=0.5, base=0.4,
    )
    eixo = eixos[0, 0]
    y = np.arange(len(tabela))[::-1]
    eixo.hlines(y, tabela["observado_de"], tabela["observado_ate"], color=AZUL, linewidth=2, zorder=2)
    eixo.scatter(tabela["observado"], y, s=64, color=AZUL, edgecolor=FUNDO, linewidth=1.5, zorder=3, label="Observado")
    eixo.scatter(tabela["previsto"], y, s=150, marker="|", color=TINTA, linewidth=2, zorder=4, label="Previsto")
    eixo.set_yticks(y, [f"{grupo} ({n})" for grupo, n in zip(tabela["grupo"].astype(str), tabela["alunos"])], color=TINTA, fontsize=10)
    eixo.annotate("Grupo (alunos)", (0, 1), xycoords="axes fraction", xytext=(-8, 7), textcoords="offset points", ha="right", fontsize=9.5, color=TINTA_2)
    marcas = np.arange(0, limite + 0.01, 0.1)
    eixo.set_xlim(0, limite + 0.02)
    eixo.set_xticks(marcas, [pct(v) for v in marcas])
    eixo.set_ylim(-0.5, len(y) - 0.5)
    eixo.grid(axis="x", color=GRADE, linewidth=0.8)
    eixo.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False, fontsize=9.5, labelcolor=TINTA, handletextpad=0.2, borderaxespad=0.2)
    aplicar_fonte(fig)
    return fig


def peso_das_features(pesos: pd.DataFrame):
    """Razão de chances de cada feature, em escala logarítmica, com o intervalo de 95%."""
    tabela = pesos.sort_values("razao_de_chances").reset_index(drop=True)
    primeira, segunda = tabela.iloc[-1], tabela.iloc[-2]
    fig, eixos = nova_figura(
        8, 3.0, f"{primeira['mudanca']} multiplica a chance de Quartzo por {numero(primeira['razao_de_chances'], 1)}; "
        f"{segunda['mudanca']}, por {numero(segunda['razao_de_chances'], 1)}",
        "Razão de chances na regressão logística, com as outras features iguais. Linha: intervalo de 95%.",
        esquerda=2.2, folga=0.3, base=0.4,
    )
    eixo = eixos[0, 0]
    for posicao, linha in tabela.iterrows():
        cor = AZUL if linha["de"] > 1 else CINZA_PONTO
        eixo.plot([linha["de"], linha["ate"]], [posicao, posicao], color=cor, linewidth=2, solid_capstyle="round", zorder=2)
        eixo.scatter(linha["razao_de_chances"], posicao, s=64, color=cor, edgecolor=FUNDO, linewidth=1.5, zorder=3)
        eixo.annotate(numero(linha["razao_de_chances"]), (linha["razao_de_chances"], posicao), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9.5, color=TINTA)
    eixo.set_xscale("log")
    eixo.minorticks_off()
    marcas = [1, 1.5, 2, 3]
    eixo.set_xlim(0.85, 3.3)
    eixo.set_xticks(marcas, [numero(m, 1) for m in marcas])
    eixo.set_yticks(tabela.index, tabela["mudanca"], color=TINTA, fontsize=10)
    eixo.set_ylim(-0.5, len(tabela) - 0.3)
    linha_de_referencia(eixo, 1, "não muda", xy=(1, len(tabela) - 0.45), xytext=(5, 0), textcoords="offset points", va="center")
    eixo.grid(axis="x", color=GRADE, linewidth=0.8)
    eixo.spines["bottom"].set_color(EIXO)
    aplicar_fonte(fig)
    return fig
