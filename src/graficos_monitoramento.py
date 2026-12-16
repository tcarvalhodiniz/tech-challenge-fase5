"""Gráfico do monitoramento: a deriva de cada variável em cada ano, com os limites de atenção e de alerta.

Recebe a tabela de src/monitoramento.py. O título sai dela.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .graficos import FUNDO, GRADE, TINTA, TINTA_2, aplicar_fonte, linha_de_referencia, nova_figura
from .monitoramento import CORTES, NOMES

# Mais claro para o ano anterior e mais escuro para o último ano medido. Par conferido com o validador de paletas:
# os dois têm contraste de 3:1 com o fundo e se distinguem também para quem não enxerga todas as cores.
CORES = ["#4a95ea", "#1b50a8"]
ARTIGOS = {"ida": "o IDA", "ieg": "o IEG", "ipv": "o IPV", "anos_atraso": "o atraso escolar", "probabilidade": "a chance prevista"}


def _numero(valor: float) -> str:
    return f"{valor:.2f}".replace(".", ",")


def _lista(nomes: list[str]) -> str:
    return nomes[0] if len(nomes) == 1 else f"{', '.join(nomes[:-1])} e {nomes[-1]}"


def titulo_da_deriva(do_ano: pd.DataFrame, ano: int) -> str:
    limites = config.MONITORAMENTO["psi"]
    alerta = [ARTIGOS[v] for v in do_ano.loc[do_ano["psi"] >= limites["alerta"], "variavel"]]
    atencao = [ARTIGOS[v] for v in do_ano.loc[do_ano["psi"].between(limites["atenção"], limites["alerta"], inclusive="left"), "variavel"]]
    if alerta:
        return f"Em {ano}, {_lista(alerta)} {'mudou' if len(alerta) == 1 else 'mudaram'} em relação aos anos do treino"
    if atencao:
        return f"Em {ano}, {_lista(atencao)} {'pede' if len(atencao) == 1 else 'pedem'} atenção, e nenhuma variável chegou ao alerta"
    return f"Em {ano}, as entradas e a chance prevista continuam parecidas com as dos anos do treino"


def deriva_por_ano(tabela: pd.DataFrame):
    """PSI de cada variável nos dois últimos anos medidos, contra os anos do treino."""
    anos = sorted(tabela["ano"].unique())[-len(CORES):]
    variaveis = [v for v in CORTES if v in set(tabela["variavel"])]
    limites = config.MONITORAMENTO["psi"]
    treino = " e ".join(str(ano) for ano in config.ANOS_TREINO)
    fig, eixos = nova_figura(
        8, 3.9, titulo_da_deriva(tabela[tabela["ano"] == anos[-1]], anos[-1]),
        f"PSI de cada variável contra os alunos de {treino}, os anos do treino. Abaixo de 0,10, a distribuição é estável; "
        "de 0,25 em diante, mudou.", esquerda=1.6, folga=0.45, base=0.5,
    )
    eixo = eixos[0, 0]
    y = {variavel: posicao for posicao, variavel in enumerate(reversed(variaveis))}
    maior = max(0.3, float(tabela["psi"].max()) * 1.2)
    for ano, cor in zip(anos, CORES[-len(anos):]):
        do_ano = tabela[tabela["ano"] == ano].set_index("variavel").reindex(variaveis)
        eixo.scatter(do_ano["psi"], [y[v] for v in variaveis], s=70, color=cor, edgecolor=FUNDO, linewidth=1.5, zorder=3, label=str(ano))
        if ano == anos[-1]:  # o valor do último ano, ao lado do ponto
            for variavel, valor in do_ano["psi"].items():
                eixo.annotate(_numero(valor), (valor, y[variavel]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9.5,
                              color=TINTA, zorder=4, bbox={"facecolor": FUNDO, "edgecolor": "none", "pad": 0.5})
    for valor, texto in ((limites["atenção"], "atenção"), (limites["alerta"], "alerta")):
        linha_de_referencia(eixo, valor, texto, xy=(valor, len(variaveis) - 0.45), xytext=(4, 0), textcoords="offset points", va="center")
    eixo.set_yticks(list(y.values()), [NOMES[v][0].upper() + NOMES[v][1:] for v in y], color=TINTA, fontsize=10)
    eixo.set_ylim(-0.6, len(variaveis) - 0.2)
    eixo.set_xlim(-maior * 0.02, maior)  # folga para o ponto no zero não ficar cortado
    marcas = np.arange(0, maior + 1e-9, 0.05)
    eixo.set_xticks(marcas, [_numero(m) if round(m * 100) % 10 == 0 else "" for m in marcas])
    eixo.grid(axis="x", color=GRADE, linewidth=0.8)
    eixo.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), frameon=False, fontsize=9.5, labelcolor=TINTA, handletextpad=0.2,
                ncols=len(anos), borderaxespad=0.2)
    eixo.tick_params(axis="x", colors=TINTA_2)
    aplicar_fonte(fig)
    return fig
