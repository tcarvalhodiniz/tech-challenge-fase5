"""O título precisa caber na figura em qualquer ambiente."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from src import graficos

TITULO = "1 ponto a menos no IPV multiplica a chance de Quartzo por 2,2; 1 ano a mais de atraso, por 1,9"


@pytest.mark.parametrize("fonte", sorted({"DejaVu Sans", graficos.FONTE}))
def test_titulo_cabe_na_figura(monkeypatch, fonte):
    """A Databricks não tem Arial e usa a DejaVu Sans, que é mais larga."""
    monkeypatch.setattr(graficos, "FONTE", fonte)
    figura, _ = graficos.nova_figura(8, 3, TITULO, "Subtítulo")
    graficos.aplicar_fonte(figura)
    titulo = figura.texts[0]
    assert titulo.get_text().split() == TITULO.split()
    assert titulo.get_window_extent(figura.canvas.get_renderer()).x1 < figura.bbox.width
    plt.close(figura)
