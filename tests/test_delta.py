from datetime import date

import numpy as np
import pandas as pd

from src.delta import registros


def test_registros_viram_tipos_nativos_do_python():
    df = pd.DataFrame(
        {
            "inteiro": pd.array([1, None], dtype="Int64"),
            "decimal": [1.5, np.nan],
            "texto": ["x", None],
            "data": [date(2020, 1, 1), None],
        }
    )
    linhas = registros(df, ["inteiro", "decimal", "texto", "data"])

    assert linhas == [(1, 1.5, "x", date(2020, 1, 1)), (None, None, None, None)]
    assert type(linhas[0][0]) is int
    assert type(linhas[0][1]) is float
