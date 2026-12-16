"""App de consumo do modelo de risco de Quartzo, para rodar no Databricks Apps.

A pessoa preenche os indicadores de um aluno, ou manda uma planilha, e o app consulta o endpoint do modelo. A
resposta vem explicada, com a faixa de risco e o que mais pesou, e com o lembrete de que a decisão é da equipe.
"""

import hashlib
import os

import altair as alt
import pandas as pd
import streamlit as st

import cliente
import leitura

ENDPOINT = os.environ.get("ENDPOINT_MODELO", "risco-quartzo")
AZUL, LARANJA, TINTA_2 = "#257de0", "#f47230", "#666666"
ESPERA = "Consultando o modelo. Se ele estiver desligado, a primeira resposta leva cerca de 30 segundos."


@st.cache_resource
def api():
    """A função do SDK que chama a API da Databricks com a identidade do app."""
    from databricks.sdk import WorkspaceClient

    return WorkspaceClient().api_client.do


@st.cache_data(ttl=300, show_spinner=False)
def versao() -> str | None:
    return cliente.versao_servida(api(), ENDPOINT)


def grafico(tabela: pd.DataFrame) -> alt.LayerChart:
    """Barras do que aumenta (laranja) e do que reduz (azul) a chance, em pontos percentuais."""
    limite = max(5.0, float(tabela["pontos"].abs().max()) * 1.3)
    base = alt.Chart(tabela).encode(
        y=alt.Y("indicador:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False, ticks=False, domain=False)),
        x=alt.X("pontos:Q", title="Pontos percentuais na chance", scale=alt.Scale(domain=[-limite, limite])),
        tooltip=[alt.Tooltip("indicador:N", title="Indicador"), alt.Tooltip("rotulo:N", title="Pontos")],
    )
    barras = base.mark_bar(size=18, cornerRadius=2).encode(color=alt.Color(
        "sentido:N", scale=alt.Scale(domain=["aumenta a chance", "reduz a chance"], range=[LARANJA, AZUL]),
        legend=alt.Legend(title=None, orient="top"),
    ))
    acima = base.transform_filter("datum.pontos >= 0").mark_text(align="left", dx=4, color=TINTA_2).encode(text="rotulo:N")
    abaixo = base.transform_filter("datum.pontos < 0").mark_text(align="right", dx=-4, color=TINTA_2).encode(text="rotulo:N")
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color=TINTA_2).encode(x="zero:Q")
    return (barras + acima + abaixo + zero).properties(height=alt.Step(40))


def um_aluno() -> None:
    with st.form("formulario"):
        # Duas linhas de três campos. Em tela estreita, as colunas viram uma lista na ordem do contrato.
        colunas, valores = st.columns(3) + st.columns(3), {}
        for i, campo in enumerate(leitura.CAMPOS):
            nome, opcoes = campo["nome"], {"help": campo["ajuda"], "key": campo["nome"]}
            with colunas[i]:
                if nome == "ano":
                    valores[nome] = st.selectbox(campo["rotulo"], list(range(campo["maximo"], campo["minimo"] - 1, -1)), **opcoes)
                elif campo["inteiro"]:
                    valores[nome] = st.number_input(
                        campo["rotulo"], min_value=campo["minimo"], max_value=campo["maximo"], value=campo["padrao"], step=1, **opcoes,
                    )
                else:
                    valores[nome] = st.number_input(
                        campo["rotulo"], min_value=float(campo["minimo"]), max_value=float(campo["maximo"]), value=float(campo["padrao"]),
                        step=0.1, format="%.1f", **opcoes,
                    )
        enviado = st.form_submit_button("Calcular a chance", type="primary")

    if enviado:
        entradas = pd.DataFrame([valores])[leitura.ENTRADAS].astype("float64")
        st.session_state.pop("aluno", None)
        with st.spinner(ESPERA):
            try:
                st.session_state["aluno"] = (entradas, *cliente.prever(api(), entradas, ENDPOINT))
            except cliente.ErroDoModelo as erro:
                st.error(str(erro).replace("linha 1: ", ""))  # com um aluno só, o número da linha não ajuda
    if "aluno" not in st.session_state:
        return

    entradas, previsao, resposta = st.session_state["aluno"]
    linha, ano = previsao.iloc[0], int(entradas["ano"].iloc[0])
    frases = leitura.explicar(linha, ano)
    st.subheader(f"{leitura.percentual(linha['probabilidade'])} de chance, risco {linha['faixa']}")
    st.caption(f"Chance de estar em Quartzo em {ano + 1}. {leitura.faixas_em_texto()}")
    for frase in frases[1:]:
        st.write(frase)
    st.altair_chart(grafico(leitura.contribuicoes(linha)), use_container_width=True)
    st.caption(
        "Cada barra compara o aluno com ele mesmo, trocando só um indicador pela média do ano (ou o atraso por "
        f"1 ano). {leitura.no_teste(linha['faixa'])} {leitura.INCERTEZA}"
    )
    with st.expander("Pedido e resposta do endpoint"):
        st.caption(f"POST {cliente.caminho(ENDPOINT)}")
        st.json(cliente.corpo(entradas))
        st.json(resposta)


def lista_de_acompanhamento() -> None:
    st.write(
        "Mande um CSV com uma linha por aluno e as colunas ano, idade, fase, ida, ieg e ipv. Outras colunas, como "
        "um código do aluno, aparecem no resultado, mas não vão para o modelo. A planilha não fica guardada no app."
    )
    st.download_button(
        "Baixar uma planilha de exemplo", leitura.para_csv(leitura.modelo_de_planilha()), file_name="exemplo_alunos.csv", mime="text/csv",
    )
    arquivo = st.file_uploader("Planilha de alunos (CSV)", type="csv")
    if arquivo is None:
        return

    conteudo = arquivo.getvalue()
    codigo = hashlib.sha256(conteudo).hexdigest()
    if st.session_state.get("lista", (None,))[0] != codigo:  # só chama o modelo quando a planilha muda
        try:
            tabela = leitura.ler_planilha(conteudo)
            with st.spinner(ESPERA):
                previsoes, _ = cliente.prever(api(), leitura.entradas(tabela), ENDPOINT)
            st.session_state["lista"] = (codigo, leitura.montar_lista(tabela, previsoes), None)
        except leitura.PlanilhaInvalida as erro:
            st.session_state["lista"] = (codigo, None, str(erro))
        except cliente.ErroDoModelo as erro:
            st.session_state["lista"] = (codigo, None, f"{erro} A linha 1 é o primeiro aluno da planilha.")

    _, resultado, problema = st.session_state["lista"]
    if problema:
        st.error(problema)
    else:
        mostrar_lista(resultado)


def mostrar_lista(resultado: pd.DataFrame) -> None:
    faixas = resultado["faixa"].value_counts()
    st.write(
        f"{len(resultado)} alunos. A lista de acompanhamento tem os {int(resultado['na_lista'].sum())} de maior chance "
        f"({leitura.FRACAO_LISTA:.0%} de cada ano). Na faixa alta, {faixas.get('alto', 0)}; na média, {faixas.get('médio', 0)}; "
        f"na baixa, {faixas.get('baixo', 0)}."
    )
    tabela = leitura.para_baixar(resultado)
    st.dataframe(tabela, hide_index=True, use_container_width=True, column_config={
        "linha": st.column_config.NumberColumn("Linha", help="Linha na planilha, contando só os alunos"),
        "chance_%": st.column_config.NumberColumn("Chance", format="%.1f%%"),
        "na_lista_de_20%": st.column_config.TextColumn("Na lista de 20%"),
        "o_que_mais_pesou": st.column_config.TextColumn("O que mais aumentou a chance"),
    })
    st.download_button("Baixar a lista", leitura.para_csv(tabela), file_name="lista_de_acompanhamento.csv", mime="text/csv")
    st.caption(leitura.INCERTEZA)


def sobre_o_modelo() -> None:
    for paragrafo in leitura.SOBRE:
        st.write(paragrafo)
    st.dataframe(pd.DataFrame([
        {"Faixa": faixa, "Chance prevista": limite, "Chegaram a Quartzo no teste": f"{parte:.0%} (de {de:.0%} a {ate:.0%})"}
        for (faixa, (parte, de, ate)), limite in zip(leitura.NO_TESTE.items(), ("15% ou mais", "de 5% a 15%", "menos de 5%"))
    ]), hide_index=True, use_container_width=True)
    st.caption(f"Endpoint {ENDPOINT}: {versao() or 'não foi possível ler a versão servida'}.")


def main() -> None:
    st.set_page_config(page_title="Risco de Quartzo", layout="centered")
    st.title("Risco de Quartzo no ano seguinte")
    st.write(
        "Para a equipe pedagógica da Passos Mágicos. O modelo estima a chance de um aluno estar na pedra Quartzo "
        "(INDE abaixo de 6) no ano seguinte, a partir dos indicadores do ano."
    )
    st.info(leitura.USO)
    aba_aluno, aba_lista, aba_sobre = st.tabs(["Um aluno", "Lista de acompanhamento", "Sobre o modelo"])
    with aba_aluno:
        um_aluno()
    with aba_lista:
        lista_de_acompanhamento()
    with aba_sobre:
        sobre_o_modelo()


if __name__ == "__main__":  # o streamlit run roda o arquivo como __main__; os testes importam as funções
    main()
