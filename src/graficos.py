"""Gráficos da análise exploratória, usados no notebook e na documentação.

Os números dos títulos saem dos dados. Para gerar de novo as imagens de docs/figuras:
    python -m src.graficos "data/BASE DE DADOS PEDE - DATATHON.xlsx" docs/figuras
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.textpath import text_to_path

from . import analise, config
from .preparacao import INDICADORES

TINTA, TINTA_2 = "#191919", "#666666"
GRADE, EIXO, FUNDO = "#e7e7e7", "#c2c2c2", "#ffffff"
AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#b9b9b9"
RAMPA_AZUL = LinearSegmentedColormap.from_list("azul", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

_instaladas = set(font_manager.get_font_names())
FONTE = next((f for f in ("Arial", "Liberation Sans") if f in _instaladas), "DejaVu Sans")


def pct(valor: float, casas: int = 0) -> str:
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


def _tinta_sobre(cor) -> str:
    """Texto claro ou escuro, o que tiver mais contraste sobre a cor de fundo."""
    canais = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(cor)]
    luminancia = 0.2126 * canais[0] + 0.7152 * canais[1] + 0.0722 * canais[2]
    return FUNDO if 1.05 / (luminancia + 0.05) > (luminancia + 0.05) / 0.06 else TINTA


def quebrar(texto: str, largura: float, tamanho: float, peso: str = "normal") -> str:
    """Quebra o texto em linhas que cabem na largura, em polegadas, todas com tamanho parecido.

    Mede na fonte em uso, porque a da Databricks é mais larga que a Arial.
    """
    fonte = font_manager.FontProperties(family=FONTE, size=tamanho, weight=peso)

    def polegadas(linha: str) -> float:
        return text_to_path.get_text_width_height_descent(linha, fonte, ismath=False)[0] / 72

    def em_linhas(limite: float) -> list[str]:
        linhas: list[str] = []
        for palavra in texto.split():
            junto = f"{linhas[-1]} {palavra}" if linhas else palavra
            if linhas and polegadas(junto) <= limite:
                linhas[-1] = junto
            else:
                linhas.append(palavra)
        return linhas

    linhas = em_linhas(largura)
    while len(linhas) > 1 and len(em_linhas(largura - 0.1)) == len(linhas):
        largura -= 0.1
        linhas = em_linhas(largura)
    return "\n".join(linhas)


def nova_figura(largura: float, altura: float, titulo: str, subtitulo: str, linhas=1, colunas=1, **grade):
    """Figura com título e subtítulo alinhados à esquerda e margens em polegadas."""
    with plt.rc_context({"font.family": FONTE}):
        titulo = quebrar(titulo, largura - 0.4, 13, "bold")
        subtitulo = quebrar(subtitulo, largura - 0.4, 9.5)
        topo = 0.22 + 0.25 * (titulo.count("\n") + 1) + 0.2 * (subtitulo.count("\n") + 1) + grade.pop("folga", 0.25)
        esquerda, direita, base = grade.pop("esquerda", 0.9), grade.pop("direita", 0.35), grade.pop("base", 0.65)
        fig, eixos = plt.subplots(linhas, colunas, figsize=(largura, altura), dpi=150, facecolor=FUNDO, squeeze=False, **grade)
        fig.subplots_adjust(left=esquerda / largura, right=1 - direita / largura, bottom=base / altura, top=1 - topo / altura)
        fig.text(0.2 / largura, 1 - 0.18 / altura, titulo, fontsize=13, fontweight="bold", color=TINTA, va="top")
        fig.text(0.2 / largura, 1 - (0.26 + 0.25 * (titulo.count("\n") + 1)) / altura, subtitulo, fontsize=9.5, color=TINTA_2, va="top")
        for eixo in eixos.flat:
            eixo.set_facecolor(FUNDO)
            for lado, borda in eixo.spines.items():
                borda.set_visible(lado == "bottom")
                borda.set_color(EIXO)
            eixo.tick_params(colors=TINTA_2, labelsize=9.5, length=0)
            eixo.set_axisbelow(True)
    return fig, eixos


def aplicar_fonte(fig) -> None:
    """Aplica a mesma fonte a todos os textos da figura."""
    for texto in fig.findobj(plt.Text):
        texto.set_fontfamily(FONTE)


def linha_de_referencia(eixo, valor: float, texto: str, vertical: bool = True, **posicao) -> None:
    linha = eixo.axvline if vertical else eixo.axhline
    linha(valor, color=TINTA_2, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
    eixo.annotate(texto, fontsize=9, color=TINTA_2, **posicao)


def saida_por_pedra(saidas: pd.DataFrame):
    """Parte dos alunos de cada pedra que não aparece no ano seguinte."""
    total = saidas.groupby("pedra")[["alunos", "sairam"]].sum().loc[analise.PEDRAS]
    taxa = total["sairam"] / total["alunos"]
    fig, eixos = nova_figura(
        8, 3.1, f"{pct(taxa['Quartzo'])} dos alunos em Quartzo não aparecem na PEDE do ano seguinte",
        "Alunos com INDE em 2022, 2023 e 2024 que não estão na aba do ano seguinte, por pedra do ano.", direita=0.7, base=0.35,
    )
    eixo = eixos[0, 0]
    y = np.arange(len(taxa))[::-1]
    eixo.barh(y, taxa, height=0.5, color=[AZUL if p == "Quartzo" else CINZA for p in taxa.index])
    for posicao, valor in zip(y, taxa):
        eixo.annotate(pct(valor), (valor, posicao), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10.5, color=TINTA)
    eixo.set_yticks(y, taxa.index, color=TINTA, fontsize=10.5)
    eixo.set_xlim(0, taxa.max() * 1.1)
    eixo.set_xticks([])
    eixo.spines["bottom"].set_visible(False)
    eixo.axvline(0, color=EIXO, linewidth=1)
    aplicar_fonte(fig)
    return fig


def transicao_de_pedras(pares: pd.DataFrame):
    """Matriz com a pedra do ano nas linhas e a do ano seguinte nas colunas."""
    contagem = analise.transicao_de_pedras(pares)
    partes = contagem.div(contagem.sum(axis=1), axis=0)
    fig, eixos = nova_figura(
        8, 5.1, "O risco de Quartzo cai a cada pedra, mas Ágata e Ametista somam mais casos",
        "Pares de treino; um aluno conta uma vez por ano. A porcentagem é sobre o total da linha.",
        esquerda=1.45, base=0.2, folga=0.75,
    )
    eixo = eixos[0, 0]
    malha = eixo.pcolormesh(partes.to_numpy(), cmap=RAMPA_AZUL, vmin=0, vmax=1, edgecolors=FUNDO, linewidth=3)
    for i in range(4):
        for j in range(4):
            tinta = _tinta_sobre(malha.to_rgba(partes.iloc[i, j])[:3])
            eixo.text(j + 0.5, i + 0.43, pct(partes.iloc[i, j]), ha="center", va="center", fontsize=13, fontweight="bold", color=tinta)
            eixo.text(j + 0.5, i + 0.7, f"{contagem.iloc[i, j]} alunos", ha="center", va="center", fontsize=9, color=tinta)
    eixo.invert_yaxis()
    eixo.xaxis.tick_top()
    eixo.set_xticks(np.arange(4) + 0.5, contagem.columns, color=TINTA, fontsize=10.5)
    eixo.set_yticks(np.arange(4) + 0.5, contagem.index, color=TINTA, fontsize=10.5)
    eixo.set_xlabel("Pedra no ano seguinte", fontsize=9.5, color=TINTA_2, labelpad=8)
    eixo.xaxis.set_label_position("top")
    eixo.set_ylabel("Pedra no ano", fontsize=9.5, color=TINTA_2, labelpad=10)
    eixo.spines["bottom"].set_visible(False)
    aplicar_fonte(fig)
    return fig


def inde_do_ano_seguinte(pares: pd.DataFrame):
    """Dispersão do INDE do ano contra o do ano seguinte, com a reta de regressão."""
    reta = analise.regressao_do_inde(pares)
    fig, eixos = nova_figura(
        8, 5.4, f"O INDE do ano explica {pct(reta['r2'])} da variação do INDE do ano seguinte",
        "Pares de treino, um ponto por aluno e ano. A reta é uma regressão linear simples.", folga=0.5,
    )
    eixo = eixos[0, 0]
    for valor, cor, rotulo, ordem in ((0, CINZA, "Outra pedra no ano seguinte", 2), (1, AZUL, "Quartzo no ano seguinte", 3)):
        grupo = pares[pares["alvo"] == valor]
        eixo.scatter(grupo["inde"], grupo["inde_destino"], s=24, color=cor, edgecolor=FUNDO, linewidth=0.6, label=rotulo, zorder=ordem)
    limites = (2.8, 9.8)
    x = np.array([pares["inde"].min(), pares["inde"].max()])
    eixo.plot(x, reta["intercepto"] + reta["inclinacao"] * x, color=TINTA, linewidth=2, solid_capstyle="round", zorder=4)
    linha_de_referencia(eixo, config.CORTE_QUARTZO, "Corte de Quartzo: INDE 6", vertical=False, xy=(limites[1], config.CORTE_QUARTZO),
                xytext=(-4, -6), textcoords="offset points", ha="right", va="top")
    eixo.set_xlim(limites)
    eixo.set_ylim(limites)
    eixo.grid(color=GRADE, linewidth=0.8)
    eixo.set_xlabel("INDE no ano", fontsize=10, color=TINTA_2)
    eixo.set_ylabel("INDE no ano seguinte", fontsize=10, color=TINTA_2)
    eixo.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False, fontsize=9.5, labelcolor=TINTA, handletextpad=0.2, borderaxespad=0.2)
    aplicar_fonte(fig)
    return fig


def separacao_dos_indicadores(separacao: pd.DataFrame):
    """AUC de cada indicador sozinho, com um ponto por ano de origem."""
    tabela = separacao.pivot(index="indicador", columns="ano", values="auc")
    tabela = tabela.loc[tabela.mean(axis=1).sort_values().index]
    fig, eixos = nova_figura(
        8, 4.4, "INDE, IPV e IDA separam melhor quem chega a Quartzo",
        "Pares de treino. Chance de um aluno que chega a Quartzo ter valor menor que o de um que não chega (AUC). "
        "O IPP não existe na aba de 2022.", esquerda=0.75, folga=0.5, base=0.45,
    )
    eixo = eixos[0, 0]
    y = np.arange(len(tabela))
    for posicao, (_, linha) in zip(y, tabela.iterrows()):
        if linha.notna().all():
            eixo.plot([linha.min(), linha.max()], [posicao, posicao], color=EIXO, linewidth=2, zorder=1)
    for ano, cor in zip(tabela.columns, (AZUL, LARANJA)):
        eixo.scatter(tabela[ano], y, s=78, color=cor, edgecolor=FUNDO, linewidth=1.6, zorder=3, label=f"Indicadores de {ano}")
    # Quando os dois anos coincidem, um ponto só, metade de cada cor
    for posicao, (_, linha) in zip(y, tabela.iterrows()):
        if linha.max() - linha.min() < 0.005 and linha.notna().all():
            eixo.plot(linha.mean(), posicao, marker="o", markersize=9.6, fillstyle="left", markerfacecolor=AZUL,
                      markerfacecoloralt=LARANJA, markeredgecolor=FUNDO, markeredgewidth=1.6, linestyle="none", zorder=4)
    linha_de_referencia(eixo, 0.5, "0,5: não separa", xy=(0.5, len(y) - 0.55), xytext=(5, 0), textcoords="offset points", va="center")
    eixo.set_yticks(y, [i.upper() for i in tabela.index], color=TINTA, fontsize=10.5)
    eixo.set_ylim(-0.6, len(y) - 0.3)
    eixo.set_xlim(0.48, 0.9)
    eixo.set_xticks(np.arange(0.5, 0.91, 0.1), [f"{v:.1f}".replace(".", ",") for v in np.arange(0.5, 0.91, 0.1)])
    eixo.grid(axis="x", color=GRADE, linewidth=0.8)
    eixo.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False, fontsize=9.5, labelcolor=TINTA, handletextpad=0.2, borderaxespad=0.2)
    aplicar_fonte(fig)
    return fig


def taxa_por_grupo(pares: pd.DataFrame, grupos: list[str], destaque: str = "Defasagem"):
    """Taxa de Quartzo no ano seguinte em cada grupo, com intervalo de 95%."""
    dados = analise.com_grupos(pares)
    geral = float(pares["alvo"].mean())
    linhas, y = [], 0.0
    for grupo in grupos:
        linhas.append((y, grupo, None))
        y += 1
        for _, linha in analise.taxa_por_grupo(dados, grupo).iterrows():
            linhas.append((y, linha[grupo], (linha, grupo)))
            y += 1
        y += 0.45
    atrasados = analise.taxa_por_grupo(dados, "Defasagem")["taxa"].iloc[0]
    fig, eixos = nova_figura(
        8, 1.35 + 0.26 * y, f"{pct(atrasados)} dos alunos com 2 anos ou mais de defasagem chegam a Quartzo",
        "Pares de treino. Ponto: parte dos alunos do grupo que está em Quartzo no ano seguinte. Linha: intervalo de 95%.",
        esquerda=2.25, folga=0.35, base=0.4,
    )
    eixo = eixos[0, 0]
    for posicao, rotulo, conteudo in linhas:
        if conteudo is None:
            eixo.annotate(rotulo, (0, posicao), xycoords=("axes fraction", "data"), xytext=(-150, 0), textcoords="offset points",
                          fontsize=10, fontweight="bold", color=TINTA, va="center")
            continue
        linha, grupo = conteudo
        cor = AZUL if grupo == destaque else "#8f8f8f"
        eixo.plot([linha["ic_inferior"], linha["ic_superior"]], [posicao, posicao], color=cor, linewidth=2, solid_capstyle="round", zorder=2)
        eixo.scatter(linha["taxa"], posicao, s=58, color=cor, edgecolor=FUNDO, linewidth=1.5, zorder=3)
        eixo.annotate(rotulo, (0, posicao), xycoords=("axes fraction", "data"), xytext=(-8, 0), textcoords="offset points",
                      fontsize=10, color=TINTA, ha="right", va="center")
    linha_de_referencia(eixo, geral, f"Todos: {pct(geral, 1)}", xy=(geral, -0.9), xytext=(5, 0), textcoords="offset points", va="center")
    eixo.set_ylim(y - 0.6, -1.4)
    eixo.set_xlim(0, 0.32)
    eixo.set_xticks(np.arange(0, 0.31, 0.1), [pct(v) for v in np.arange(0, 0.31, 0.1)])
    eixo.set_yticks([])
    eixo.grid(axis="x", color=GRADE, linewidth=0.8)
    aplicar_fonte(fig)
    return fig


def mudanca_de_escala(prepared: pd.DataFrame, indicadores: tuple[str, ...] = ("ips", "iaa"), destaque: int = 2023):
    """Distribuição dos indicadores por ano, com o ano atípico em destaque."""
    com_inde = prepared[prepared["inde"].notna()]
    do_ano = com_inde[com_inde["ano"] == destaque]
    fig, eixos = nova_figura(
        8, 4.1, f"Em {destaque}, {pct((do_ano['ips'] < 3).mean())} dos alunos têm IPS abaixo de 3 e {pct((do_ano['iaa'] == 0).mean())} têm IAA zero",
        "Parte dos alunos com INDE em cada faixa de 1 ponto do indicador, por ano.", len(indicadores), len(config.ANOS),
        sharex=True, sharey=True, folga=0.5, esquerda=0.95, base=0.4,
    )
    limites = np.arange(0, 11)
    for i, indicador in enumerate(indicadores):
        for j, ano in enumerate(config.ANOS):
            eixo = eixos[i, j]
            valores = com_inde.loc[com_inde["ano"] == ano, indicador].dropna()
            partes = np.histogram(valores, bins=limites)[0] / len(valores)
            eixo.bar(limites[:-1] + 0.5, partes, width=0.82, color=AZUL if ano == destaque else CINZA)
            eixo.grid(axis="y", color=GRADE, linewidth=0.8)
            eixo.set_yticks([0, 0.2, 0.4, 0.6], [pct(v) for v in (0, 0.2, 0.4, 0.6)])
            eixo.set_xticks([0, 5, 10])
            eixo.set_ylim(0, 0.7)
            if i == 0:
                eixo.set_title(str(ano), fontsize=10.5, color=TINTA, pad=6)
            if j == 0:
                eixo.set_ylabel(indicador.upper(), fontsize=10.5, color=TINTA, rotation=0, ha="right", va="center", labelpad=6)
    fig.subplots_adjust(hspace=0.28, wspace=0.12)
    aplicar_fonte(fig)
    return fig


def perfis_de_alunos(resumo: pd.DataFrame):
    """Posição média de cada perfil nos indicadores e o que aconteceu com o grupo no ano seguinte."""
    baixo = resumo.loc[analise.PERFIL_BAIXO]
    colunas = analise.INDICADORES_DOS_PERFIS
    fig, eixos = nova_figura(
        9.4, 3.7, f"Um perfil com {pct(baixo['alunos'] / resumo['alunos'].sum())} dos alunos concentra {pct(baixo['parte_dos_casos'])} dos casos de Quartzo",
        "Pares de treino, agrupados por k-means. Célula: posição média do grupo no ano, de 0 (menor) a 100 (maior).",
        esquerda=2.75, direita=2.6, base=0.25, folga=0.55,
    )
    eixo = eixos[0, 0]
    valores = resumo[colunas].to_numpy()
    malha = eixo.pcolormesh(valores, cmap=RAMPA_AZUL, vmin=0.1, vmax=1.15, edgecolors=FUNDO, linewidth=3)
    for i in range(len(resumo)):
        for j in range(len(colunas)):
            eixo.text(j + 0.5, i + 0.5, f"{valores[i, j] * 100:.0f}", ha="center", va="center", fontsize=11, color=_tinta_sobre(malha.to_rgba(valores[i, j])[:3]))
        linha = resumo.iloc[i]
        for x, texto in ((7.0, f"{int(linha['alunos'])}"), (9.0, pct(linha["taxa"]))):
            eixo.text(x, i + 0.5, texto, ha="center", va="center", fontsize=11, color=TINTA, fontweight="bold" if x == 9.0 else "normal", clip_on=False)
    eixo.set_xlim(0, len(colunas))
    eixo.invert_yaxis()
    for x, texto in ((7.0, "Alunos"), (9.0, "Quartzo no\nano seguinte")):
        eixo.text(x, -0.12, texto, ha="center", va="bottom", fontsize=9.5, color=TINTA_2, clip_on=False)
    eixo.xaxis.tick_top()
    eixo.set_xticks(np.arange(len(colunas)) + 0.5, [c.upper() for c in colunas], color=TINTA, fontsize=10)
    eixo.set_yticks(np.arange(len(resumo)) + 0.5, [textwrap.fill(nome, 24) for nome in resumo.index], color=TINTA, fontsize=10)
    eixo.spines["bottom"].set_visible(False)
    aplicar_fonte(fig)
    return fig


GRUPOS_COMPARADOS = ["Defasagem", "Fase", "Gênero", "Escola", "Tempo no programa"]


def todas(prepared: pd.DataFrame, pares: pd.DataFrame) -> dict:
    """Todas as figuras da análise. A relação com o alvo usa só os pares de treino."""
    from .pares import identificar_alunos

    treino = pares[pares["conjunto"] == "treino"].reset_index(drop=True)
    indicadores = ["inde"] + INDICADORES
    return {
        "01_saida_por_pedra": saida_por_pedra(analise.saida_por_pedra(prepared.assign(id_aluno=identificar_alunos(prepared)))),
        "02_transicao_de_pedras": transicao_de_pedras(treino),
        "03_inde_do_ano_seguinte": inde_do_ano_seguinte(treino),
        "04_separacao_dos_indicadores": separacao_dos_indicadores(analise.separacao_dos_indicadores(treino, indicadores)),
        "05_taxa_por_grupo": taxa_por_grupo(treino, GRUPOS_COMPARADOS),
        "06_mudanca_de_escala": mudanca_de_escala(prepared),
        "07_perfis_de_alunos": perfis_de_alunos(analise.resumo_dos_perfis(treino, analise.perfis_de_alunos(treino))),
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from . import ingestao, preparacao, qualidade
    from .pares import montar_pares

    planilha, pasta = sys.argv[1], Path(sys.argv[2])
    anos = [preparacao.preparar_ano(ingestao.montar_raw(ingestao.ler_aba(planilha, ano), ano, "", "")[0], ano)[0] for ano in config.ANOS]
    base, _ = qualidade.ajustar_escala(pd.concat(anos, ignore_index=True))
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, figura in todas(base, montar_pares(base)[0]).items():
        figura.savefig(pasta / f"{nome}.png")
        print(pasta / f"{nome}.png")
