"""Pruebas de las gráficas del algoritmo genético: convergencia y función objetivo."""
import ast
import io
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.figure import Figure

from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import ParametrosGA, ProblemaPaisaje
from integradora.optimizacion.genetico import (
    FilaGeneracion,
    ResultadoGenetico,
    comparar_corridas,
    ejecutar_genetico,
)
from integradora.visual import optimizacion as modulo
from integradora.visual.optimizacion import dibujar_convergencia, dibujar_corridas, dibujar_funcion
from tests.utiles import problema_optimizacion

# Cualquier aviso de matplotlib o numpy es un fallo: la salida debe quedar limpia.
pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(autouse=True)
def _cerrar_figuras():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def ejemplo():
    return cargar_ejemplo("optimizacion_funcion.json").problema


@pytest.fixture(scope="module")
def corrida(ejemplo):
    return ejecutar_genetico(ejemplo)


@pytest.fixture(scope="module")
def paisaje():
    return cargar_ejemplo("optimizacion_paisaje.json").problema


def _renderizar(fig: Figure) -> None:
    """``savefig``: lo que hace ``st.pyplot``; saca a la luz los avisos y errores de dibujo."""
    fig.savefig(io.BytesIO(), format="png")


def _textos(fig: Figure) -> list[str]:
    return [t.get_text() for eje in fig.axes for t in eje.texts]


def _nubes(fig: Figure) -> list[PathCollection]:
    """Las nubes de puntos (``scatter``) del primer eje, en el orden en que se dibujaron."""
    return [c for c in fig.axes[0].collections if isinstance(c, PathCollection)]


def _nube(fig: Figure, etiqueta: str) -> PathCollection:
    (nube,) = [c for c in _nubes(fig) if c.get_label() == etiqueta]
    return nube


# ---------------------------------------------------------------------------
# Convergencia
# ---------------------------------------------------------------------------


def test_convergencia_dos_lineas(corrida):
    fig = dibujar_convergencia(corrida)
    eje = fig.axes[0]
    mejor, promedio = eje.get_lines()
    assert [mejor.get_label(), promedio.get_label()] == ["Mejor", "Promedio"]
    assert list(mejor.get_xdata()) == list(range(121))
    assert list(mejor.get_ydata()) == [f.mejor_fitness for f in corrida.generaciones]
    assert list(promedio.get_ydata()) == [f.fitness_medio for f in corrida.generaciones]
    assert eje.get_legend() is not None
    assert eje.get_xlabel() == "Generación"
    _renderizar(fig)


def test_convergencia_sin_valores_evaluables_avisa_y_no_falla():
    resultado = ejecutar_genetico(problema_optimizacion("log(x)", {"x": (-5, -1)}))
    fig = dibujar_convergencia(resultado)
    assert any("se pudo evaluar" in texto for texto in _textos(fig))
    assert fig.axes[0].get_lines() == []
    _renderizar(fig)


def test_convergencia_con_algunas_generaciones_sin_valor():
    filas = [
        FilaGeneracion(0, math.nan, math.nan, {"x": 0.0}, 4, 4),
        FilaGeneracion(1, 2.0, 1.0, {"x": 1.0}, 8, 4),
        FilaGeneracion(2, 3.0, math.nan, {"x": 2.0}, 12, 4),
    ]
    resultado = ResultadoGenetico({"x": 2.0}, 3.0, True, filas, [{"x": 2.0}], 12, 0.1, 1)
    fig = dibujar_convergencia(resultado)
    assert len(fig.axes[0].get_lines()) == 2  # los huecos son ``nan``: la línea se corta
    _renderizar(fig)


# ---------------------------------------------------------------------------
# Función objetivo: una variable
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def parabola():
    problema = problema_optimizacion("-(x - 3)**2 + 5", {"x": (-10, 10)})
    return problema, ejecutar_genetico(problema)


def test_funcion_una_variable(parabola):
    problema, resultado = parabola
    fig = dibujar_funcion(problema, resultado)
    eje = fig.axes[0]
    (curva,) = eje.get_lines()
    xs, ys = np.asarray(curva.get_xdata()), np.asarray(curva.get_ydata())
    assert len(xs) == 60 and xs[0] == -10 and xs[-1] == 10
    assert np.allclose(ys, -((xs - 3) ** 2) + 5)

    poblacion = _nube(fig, "Población final").get_offsets()
    assert len(poblacion) == 60
    assert np.allclose(poblacion[:, 1], -((poblacion[:, 0] - 3) ** 2) + 5)
    (mejor,) = _nube(fig, "Mejor").get_offsets()
    assert mejor[0] == resultado.mejor_individuo["x"]
    assert mejor[1] == resultado.mejor_fitness
    assert (eje.get_xlabel(), eje.get_ylabel()) == ("x", "f(x)")
    _renderizar(fig)


def test_funcion_con_dominio_invalido_no_lanza():
    problema = problema_optimizacion("log(x)", {"x": (-5, 5)})
    resultado = ejecutar_genetico(problema)
    fig = dibujar_funcion(problema, resultado)
    (curva,) = fig.axes[0].get_lines()
    ys = np.asarray(curva.get_ydata())
    assert int(np.isnan(ys).sum()) == 30  # los 30 puntos de la malla con x <= 0
    assert np.isfinite(_nube(fig, "Población final").get_offsets()).all()
    _renderizar(fig)


def test_funcion_dos_variables_deja_en_blanco_donde_no_existe():
    problema = problema_optimizacion("log(x) + y", {"x": (-5, 5), "y": (0, 1)})
    fig = dibujar_funcion(problema, ejecutar_genetico(problema))
    (malla,) = [c for c in fig.axes[0].collections if isinstance(c, QuadMesh)]
    huecos = np.ma.getmaskarray(malla.get_array())
    assert huecos.sum() == 30 * 60  # 30 columnas de la malla con x <= 0, de 60 filas
    assert huecos[:, :30].all() and not huecos[:, 30:].any()
    _renderizar(fig)


def test_funcion_que_no_se_evalua_en_ningun_punto_avisa():
    for variables in ({"x": (-5, -1)}, {"x": (-5, -1), "y": (0, 1)}):
        problema = problema_optimizacion("log(x) + 0", variables)
        resultado = ejecutar_genetico(problema)
        fig = dibujar_funcion(problema, resultado)
        assert any("no se puede evaluar" in texto for texto in _textos(fig))
        _renderizar(fig)


def test_funcion_con_variable_fija_no_avisa_de_limites_iguales():
    for variables in ({"x": (2, 2)}, {"x": (2, 2), "y": (0, 1)}):
        problema = problema_optimizacion("x + 1", variables)
        fig = dibujar_funcion(problema, ejecutar_genetico(problema))
        assert fig is not None
        _renderizar(fig)


def test_funcion_constante_se_dibuja_sin_avisos():
    for variables in ({"x": (0, 1)}, {"x": (0, 1), "y": (0, 1)}):
        problema = problema_optimizacion("5 + 0*x", variables)
        _renderizar(dibujar_funcion(problema, ejecutar_genetico(problema)))


def test_funcion_con_variable_entera_dibuja_la_poblacion_en_enteros():
    problema = problema_optimizacion("-(n - 3.2)**2", {"n": (1, 5, "entero")})
    resultado = ejecutar_genetico(problema)
    fig = dibujar_funcion(problema, resultado)
    xs = _nube(fig, "Población final").get_offsets()[:, 0]
    assert all(float(x).is_integer() for x in xs)
    _renderizar(fig)


# ---------------------------------------------------------------------------
# Función objetivo: dos variables, 0 o 3 y más
# ---------------------------------------------------------------------------


def test_funcion_dos_variables(ejemplo, corrida):
    fig = dibujar_funcion(ejemplo, corrida)
    eje = fig.axes[0]
    (malla,) = [c for c in eje.collections if isinstance(c, QuadMesh)]
    assert malla.get_array().shape == (60, 60)
    assert len(fig.axes) == 2  # el eje y la barra de color

    poblacion = _nube(fig, "Población final").get_offsets()
    assert len(poblacion) == 60
    (mejor,) = _nube(fig, "Mejor").get_offsets()
    assert tuple(mejor) == (corrida.mejor_individuo["x"], corrida.mejor_individuo["y"])
    assert sum(len(nube.get_offsets()) for nube in _nubes(fig)) == 61
    assert (eje.get_xlabel(), eje.get_ylabel()) == ("x", "y")
    _renderizar(fig)


def test_funcion_dos_variables_pone_cada_variable_en_su_eje():
    problema = problema_optimizacion("a - 2*b", {"a": (0, 10), "b": (-1, 1)}, objetivo="min")
    fig = dibujar_funcion(problema, ejecutar_genetico(problema))
    eje = fig.axes[0]
    assert (eje.get_xlabel(), eje.get_ylabel()) == ("a", "b")
    assert eje.get_xlim()[1] == pytest.approx(10, abs=0.6)
    assert eje.get_ylim()[1] == pytest.approx(1, abs=0.2)


def test_funcion_tres_variables_devuelve_none():
    problema = problema_optimizacion("x + y + z", {"x": (0, 1), "y": (0, 1), "z": (0, 1)})
    assert dibujar_funcion(problema, ejecutar_genetico(problema)) is None


def test_funcion_sin_variables_devuelve_none():
    problema = problema_optimizacion("5", {})
    fila = FilaGeneracion(0, 5.0, 5.0, {}, 1, 1)
    resultado = ResultadoGenetico({}, 5.0, True, [fila], [{}], 1, 0.1, 1)
    assert dibujar_funcion(problema, resultado) is None


# ---------------------------------------------------------------------------
# Función objetivo: paisaje discreto
# ---------------------------------------------------------------------------


def test_paisaje_dibuja_una_barra_por_estado(paisaje):
    resultado = ejecutar_genetico(paisaje)
    fig = dibujar_funcion(paisaje, resultado)
    eje = fig.axes[0]
    assert [barra.get_height() for barra in eje.patches] == paisaje.valores
    assert [barra.get_x() + barra.get_width() / 2 for barra in eje.patches] == pytest.approx(
        paisaje.estados
    )
    poblacion = _nube(fig, "Población final").get_offsets()
    assert len(poblacion) == paisaje.parametros.poblacion
    valor_de = dict(zip(paisaje.estados, paisaje.valores))
    assert all(valor_de[x] == pytest.approx(y) for x, y in poblacion)
    (mejor,) = _nube(fig, "Mejor").get_offsets()
    assert mejor[0] == resultado.mejor_individuo["x"]
    assert mejor[1] == valor_de[mejor[0]] == resultado.mejor_fitness
    assert "máximo" in eje.get_title()
    _renderizar(fig)


def test_paisaje_minimizar_lo_dice_en_el_titulo(paisaje):
    minimizar = ProblemaPaisaje(
        paisaje.dominio_min, paisaje.dominio_max, paisaje.paso, paisaje.valores, "min", paisaje.parametros
    )
    fig = dibujar_funcion(minimizar, ejecutar_genetico(minimizar))
    assert "mínimo" in fig.axes[0].get_title()


def test_paisaje_largo_se_dibuja_como_linea():
    valores = [math.sin(i / 20) for i in range(500)]
    paisaje = ProblemaPaisaje(0, 499, 1, valores, "max", ParametrosGA(poblacion=10, generaciones=5))
    fig = dibujar_funcion(paisaje, ejecutar_genetico(paisaje))
    eje = fig.axes[0]
    assert len(eje.patches) == 0
    (linea,) = eje.get_lines()
    assert len(linea.get_xdata()) == 500
    _renderizar(fig)


def test_paisaje_de_un_solo_estado():
    paisaje = ProblemaPaisaje(2, 2, 1, [7.0], "max", ParametrosGA(poblacion=4, generaciones=2, elitismo=0))
    fig = dibujar_funcion(paisaje, ejecutar_genetico(paisaje))
    (mejor,) = _nube(fig, "Mejor").get_offsets()
    assert tuple(mejor) == (2.0, 7.0)
    _renderizar(fig)


# ---------------------------------------------------------------------------
# Higiene de las figuras
# ---------------------------------------------------------------------------


def test_figuras_se_cierran(ejemplo, corrida, parabola, paisaje):
    """Se crean con ``Figure`` y no con pyplot: pyplot las dejaría abiertas en cada rerun."""
    antes = plt.get_fignums()
    figuras = [
        dibujar_convergencia(corrida),
        dibujar_funcion(ejemplo, corrida),
        dibujar_funcion(*parabola),
        dibujar_funcion(paisaje, ejecutar_genetico(paisaje)),
    ]
    assert all(type(fig) is Figure for fig in figuras)
    assert plt.get_fignums() == antes
    importados = {
        nodo.module if isinstance(nodo, ast.ImportFrom) else alias.name
        for nodo in ast.walk(ast.parse(Path(modulo.__file__).read_text(encoding="utf-8")))
        if isinstance(nodo, (ast.Import, ast.ImportFrom))
        for alias in (getattr(nodo, "names", None) or [None])
    }
    assert not any(nombre and nombre.startswith("matplotlib.pyplot") for nombre in importados)


# ---------------------------------------------------------------------------
# Varias corridas
# ---------------------------------------------------------------------------


def test_corridas_una_barra_por_semilla_y_la_media(ejemplo):
    tabla, resumen = comparar_corridas(ejemplo, 5)
    fig = dibujar_corridas(tabla, resumen)
    eje = fig.axes[0]
    barras = [rect.get_height() for rect in eje.patches]
    assert barras == list(tabla["Mejor fitness"])
    assert [t.get_text() for t in eje.get_xticklabels()] == [str(s) for s in tabla["Semilla"]]
    (media,) = [linea for linea in eje.get_lines() if linea.get_label().startswith("Media")]
    assert list(media.get_ydata()) == [resumen["media"]] * 2
    assert eje.get_xlabel() == "Semilla"
    assert eje.get_legend() is not None
    _renderizar(fig)


def test_corridas_sin_valores_avisa_y_no_falla():
    problema = problema_optimizacion("log(x)", {"x": (-5, -1)}, poblacion=6, generaciones=3)
    tabla, resumen = comparar_corridas(problema, 3)
    fig = dibujar_corridas(tabla, resumen)
    assert any("se pudo evaluar" in texto for texto in _textos(fig))
    _renderizar(fig)


def test_corridas_con_algunas_sin_valor_no_dibuja_su_barra():
    problema = problema_optimizacion("sqrt(x)", {"x": (-1, 0.0001)}, poblacion=2, generaciones=1, elitismo=0)
    tabla, resumen = comparar_corridas(problema, 4)
    fig = dibujar_corridas(tabla, resumen)
    _renderizar(fig)
    assert len(fig.axes[0].patches) == int(tabla["Mejor fitness"].notna().sum())


def test_corridas_muchas_no_ponen_una_etiqueta_por_barra():
    tabla, resumen = comparar_corridas(problema_optimizacion("-x**2", {"x": (-5, 5)}, poblacion=4, generaciones=2), 100)
    fig = dibujar_corridas(tabla, resumen)
    assert len(fig.axes[0].get_xticklabels()) <= 25
    _renderizar(fig)
