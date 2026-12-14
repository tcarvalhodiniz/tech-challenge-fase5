import pandas as pd
import pytest

from src import ingestao


@pytest.mark.parametrize(
    "original, esperado",
    [
        ("Instituição de ensino", "instituicao_de_ensino"),
        ("Nº Av", "no_av"),
        ("INDE 2023", "inde_2023"),
        ("Ativo/ Inativo.1", "ativo_inativo_1"),
        ("Gênero", "genero"),
    ],
)
def test_nome_coluna(original, esperado):
    assert ingestao.nome_coluna(original) == esperado


def _planilha():
    return pd.DataFrame(
        {
            "RA": ["RA-1", "RA-2"],
            "Nome Anonimizado": ["Aluno-1", "Aluno-2"],
            "Avaliador1": ["Pessoa A", "Pessoa B"],
            "Avaliador2": ["Pessoa C", None],
            "INDE 2023": ["7.5", None],
        }
    )


def test_montar_raw_tira_nomes_de_aluno_e_avaliador():
    raw, colunas, descartadas = ingestao.montar_raw(_planilha(), 2023, "abc", "teste")

    assert descartadas == ["Nome Anonimizado", "Avaliador1", "Avaliador2"]
    assert not [c for c in raw.columns if c.startswith(("nome", "avaliador"))]
    assert [nome for nome, _, _ in colunas] == list(raw.columns)
    assert ("inde_2023", "STRING", "Coluna original: INDE 2023") in colunas


def test_montar_raw_guarda_linha_de_origem_e_nulos():
    raw, _, _ = ingestao.montar_raw(_planilha(), 2023, "abc", "teste")

    assert raw["_linha"].tolist() == [2, 3]
    assert raw.loc[1, "inde_2023"] is None
    assert raw["_aba"].unique().tolist() == ["PEDE2023"]


def test_montar_raw_recusa_nomes_repetidos():
    planilha = pd.DataFrame({"Fase Ideal": ["1"], "Fase ideal": ["2"]})
    with pytest.raises(ValueError):
        ingestao.montar_raw(planilha, 2023, "abc", "teste")
