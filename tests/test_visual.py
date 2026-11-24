"""Pruebas de la visualización de grafos y laberintos."""
import ast
import io
import math
import time
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

from integradora.busqueda.bfs import bfs
from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import ResultadoBusqueda
from integradora.comparativa.tabla import ejecutar_comparativa, tabla_comparativa
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import Heuristica, ProblemaGrafo, ProblemaLaberinto
from integradora.visual import estilo
from integradora.visual import comparativa as modulo_comparativa
from integradora.visual import grafo as modulo_grafo
from integradora.visual import optimizacion as modulo_optimizacion
from integradora.visual import laberinto as modulo_laberinto
from integradora.visual.comparativa import dibujar_desempeno
from integradora.visual.estilo import (
    COLOR_ALGORITMO_DESCONOCIDO,
    COLORES_ALGORITMO,
    COLOR_INICIO,
    COLOR_NODO,
    COLOR_OBJETIVO,
    COLOR_PARED,
    COLOR_RUTA,
    COLOR_VISITADO,
    MAX_CELDAS_NUMEROS,
    MAX_NODOS_DETALLE,
)
from integradora.visual.grafo import calcular_layout, dibujar_grafo
from integradora.visual.laberinto import dibujar_laberinto

# Cualquier aviso de matplotlib o networkx es un fallo: la salida debe quedar limpia.
pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(autouse=True)
def _cerrar_figuras():
    """Cierra al final de cada prueba lo que haya quedado abierto en pyplot."""
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Ayudas
# ---------------------------------------------------------------------------


def _problema(ejemplo: str):
    return cargar_ejemplo(ejemplo).problema


def _grafo(
    adyacencia: dict[str, list[str]],
    dirigido: bool = True,
    tipo: str = "grafo",
    **extra,
) -> ProblemaGrafo:
    """Grafo sin costos a partir de listas de vecinos."""
    return ProblemaGrafo(
        adyacencia={n: {v: 1.0 for v in vecinos} for n, vecinos in adyacencia.items()},
        dirigido=dirigido,
        ponderado=False,
        tipo=tipo,
        **extra,
    )


def _cadena(n: int, dirigido: bool = True) -> ProblemaGrafo:
    """Cadena n0 -> n1 -> ... -> n{n-1}."""
    return _grafo(
        {f"n{i}": ([f"n{i + 1}"] if i < n - 1 else []) for i in range(n)}, dirigido=dirigido
    )


def _ciclo(n: int) -> ProblemaGrafo:
    """Ciclo no dirigido de n nodos (no es un DAG)."""
    return _grafo({f"n{i}": [f"n{(i + 1) % n}", f"n{(i - 1) % n}"] for i in range(n)}, False)


def _bfs(problema, inicio, objetivo) -> ResultadoBusqueda:
    return bfs(crear_espacio(problema), inicio, objetivo, registrar=False)


def _resultado(ruta=None, orden=None, encontrada=False) -> ResultadoBusqueda:
    """Resultado armado a mano, para probar entradas raras."""
    return ResultadoBusqueda(
        algoritmo="BFS",
        encontrada=encontrada,
        ruta=ruta,
        costo=None,
        orden_expansion=orden if orden is not None else [],
        pasos=[],
        expansiones=0,
        generados=0,
    )


def _renderizar(fig: Figure) -> None:
    """Dibuja de verdad la figura, como lo haría ``st.pyplot``."""
    fig.savefig(io.BytesIO(), format="png")


def _textos(fig: Figure) -> list[str]:
    return [texto.get_text() for texto in fig.axes[0].texts]


def _es_color(rgba, esperado: str) -> bool:
    return bool(np.allclose(rgba, mcolors.to_rgba(esperado)))


def _color_de_nodo(fig: Figure, nodos: list[str], nodo: str):
    """Color de relleno de ``nodo`` en la primera colección (una por nodo, en orden)."""
    return fig.axes[0].collections[0].get_facecolor()[nodos.index(nodo)]


def _color_de_celda(fig: Figure, fila: int, columna: int):
    imagen = fig.axes[0].images[0]
    return imagen.cmap(imagen.norm(np.asarray(imagen.get_array())))[fila, columna]


def _libre(filas: int, columnas: int) -> ProblemaLaberinto:
    return ProblemaLaberinto(
        matriz=[[0] * columnas for _ in range(filas)],
        inicio=(0, 0),
        objetivo=(filas - 1, columnas - 1),
    )


def _resultado_laberinto(problema: ProblemaLaberinto) -> ResultadoBusqueda:
    return bfs(crear_espacio(problema), problema.inicio, problema.objetivo, registrar=False)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def test_layout_usa_posiciones():
    p = _problema("grafo_extendido.json")
    layout = calcular_layout(p)
    assert layout["A"] == (0.0, 2.0)
    assert layout["B"] == (2.0, 3.0)


def test_layout_posiciones_parciales_cubre_todos_los_nodos():
    p = _problema("grafo_extendido.json")
    assert set(p.posiciones) == {"A", "B"}  # solo A y B traen posición
    layout = calcular_layout(p)
    assert list(layout) == list(p.adyacencia)
    assert len(layout) == 8
    for x, y in layout.values():
        assert math.isfinite(x) and math.isfinite(y)
    assert layout["A"] == (0.0, 2.0)


def test_layout_son_tuplas_de_floats_de_python():
    for ejemplo in ("grafo_extendido.json", "grafo_lista.json", "arbol_dirigido.json"):
        for punto in calcular_layout(_problema(ejemplo)).values():
            assert isinstance(punto, tuple) and len(punto) == 2
            assert all(type(valor) is float for valor in punto)


def test_layout_con_todas_las_posiciones_las_respeta_sin_calcular_nada(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("no se debía calcular ningún layout")

    monkeypatch.setattr(nx, "spring_layout", prohibido)
    monkeypatch.setattr(nx, "circular_layout", prohibido)
    p = _grafo({"a": ["b"], "b": []}, posiciones={"b": (3.0, 4.0), "a": (-1.0, 0.5)})
    assert calcular_layout(p) == {"a": (-1.0, 0.5), "b": (3.0, 4.0)}


def test_layout_posiciones_parciales_con_mas_de_150_nodos_es_barato(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("con tantos nodos no se debe usar spring_layout")

    monkeypatch.setattr(nx, "spring_layout", prohibido)
    p = _cadena(MAX_NODOS_DETALLE + 50)
    p.posiciones = {"n0": (0.0, 2.0), "n1": (2.0, 3.0)}
    layout = calcular_layout(p)
    assert list(layout) == list(p.adyacencia)
    assert layout["n0"] == (0.0, 2.0) and layout["n1"] == (2.0, 3.0)
    assert all(math.isfinite(x) and math.isfinite(y) for x, y in layout.values())


def test_layout_ignora_posiciones_invalidas_y_de_nodos_que_no_existen():
    p = _grafo(
        {"a": ["b"], "b": ["c"], "c": ["d"], "d": ["e"], "e": ["f"], "f": []},
        posiciones={
            "a": (1.0, 1.0),
            "b": (math.nan, 0.0),
            "c": (math.inf, 2.0),
            "d": (10**400, 0),  # no cabe en un float
            "e": ("x", "y"),
            "z": (9.0, 9.0),  # no es un nodo del grafo
        },
    )
    layout = calcular_layout(p)
    assert set(layout) == {"a", "b", "c", "d", "e", "f"}
    assert layout["a"] == (1.0, 1.0)
    assert all(math.isfinite(x) and math.isfinite(y) for x, y in layout.values())


def test_layout_arbol_por_capas():
    layout = calcular_layout(_problema("arbol_dirigido.json"))
    assert layout["x1"][0] > layout["x0"][0]
    assert layout["x3"][0] > layout["x1"][0]
    assert layout["x2"][0] == layout["x1"][0]  # hermanos, misma capa


def test_layout_capas_reparte_cada_capa_alrededor_de_cero():
    p = _grafo({"r": ["a", "b", "c"], "a": [], "b": [], "c": []}, tipo="arbol")
    layout = calcular_layout(p)
    ys = [layout[n][1] for n in ("a", "b", "c")]
    assert len(set(ys)) == 3
    assert sum(ys) == pytest.approx(0.0)
    assert layout["r"][1] == pytest.approx(0.0)
    assert ys == sorted(ys, reverse=True)  # el primer hijo arriba


def test_layout_capas_dirigido_sin_ciclos_aunque_no_sea_arbol():
    p = _grafo({"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []})
    layout = calcular_layout(p)
    assert layout["A"][0] < layout["B"][0] == layout["C"][0] < layout["D"][0]


def test_layout_dirigido_con_ciclos_no_va_por_capas():
    p = _grafo({"A": ["B"], "B": ["C"], "C": ["A"]})
    layout = calcular_layout(p)
    assert len({punto for punto in layout.values()}) == 3
    assert not (layout["A"][0] < layout["B"][0] < layout["C"][0] and layout["A"][1] == 0.0)


@pytest.mark.parametrize(
    "problema, inicio, raiz",
    [
        # 1) el argumento inicio manda sobre el inicio del problema
        (_grafo({"a": ["b"], "b": ["c"], "c": []}, tipo="arbol", inicio="a"), "b", "b"),
        # 2) sin argumento, el inicio del problema
        (_grafo({"a": ["b"], "b": ["c"], "c": []}, tipo="arbol", inicio="b"), None, "b"),
        # 3) un inicio que no es nodo se ignora y se cae a la regla siguiente
        (_grafo({"a": ["b"], "b": ["c"], "c": []}, tipo="arbol", inicio="zzz"), "yyy", "a"),
        # 4) primer nodo (en orden) sin aristas entrantes, aunque no sea la primera llave
        (_grafo({"b": [], "a": ["b"]}, tipo="arbol"), None, "a"),
        # 5) si todos tienen aristas entrantes, el primer nodo
        (_grafo({"a": ["b"], "b": ["a"]}, tipo="arbol"), None, "a"),
    ],
)
def test_layout_capas_eleccion_de_la_raiz(problema, inicio, raiz):
    layout = calcular_layout(problema, inicio)
    assert layout[raiz][0] == min(x for x, _ in layout.values())
    assert layout[raiz][0] == 0.0


def test_layout_capas_lo_inalcanzable_va_en_la_capa_siguiente_a_la_ultima():
    p = _grafo({"r": ["a"], "a": ["b"], "b": [], "s": ["t"], "t": []})
    layout = calcular_layout(p, "r")
    assert [layout[n][0] for n in ("r", "a", "b")] == [0.0, 1.0, 2.0]
    assert layout["s"][0] == layout["t"][0] == 3.0
    assert layout["s"][1] != layout["t"][1]


def test_layout_capas_un_destino_que_no_es_llave_no_falla():
    p = _grafo({"a": ["b", "c"]}, tipo="arbol")
    layout = calcular_layout(p)
    assert set(layout) == {"a", "b", "c"}
    assert layout["b"][0] > layout["a"][0]


def test_layout_capas_arbol_con_ciclo_no_falla():
    p = _grafo({"a": ["b"], "b": ["c"], "c": ["a", "c"]}, tipo="arbol")
    layout = calcular_layout(p)
    assert [layout[n][0] for n in ("a", "b", "c")] == [0.0, 1.0, 2.0]


def test_layout_vacio():
    assert calcular_layout(_grafo({})) == {}
    assert calcular_layout(_grafo({}, tipo="arbol"), "a") == {}


def test_layout_cubre_todos_los_nodos():
    # Dos triángulos sin conexión entre sí y un nodo aislado.
    p = _grafo(
        {
            "a": ["b", "c"], "b": ["a", "c"], "c": ["a", "b"],
            "d": ["e", "f"], "e": ["d", "f"], "f": ["d", "e"],
            "g": [],
        },
        dirigido=False,
    )
    layout = calcular_layout(p)
    assert set(layout) == set(p.adyacencia)
    assert len(layout) == 7
    for x, y in layout.values():
        assert math.isfinite(x) and math.isfinite(y)


def test_layout_general_es_determinista_y_no_usa_kamada_kawai(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("kamada_kawai_layout necesita scipy")

    monkeypatch.setattr(nx, "kamada_kawai_layout", prohibido)
    p = _problema("grafo_lista.json")  # no dirigido: layout general
    assert calcular_layout(p) == calcular_layout(p)
    assert len(set(calcular_layout(p).values())) == 8


def test_layout_general_no_depende_de_los_costos():
    # Con los costos como pesos de spring_layout el layout cambiaría (o se rompería con
    # costos negativos); las aristas deben atraer igual valgan lo que valgan.
    adyacencia = {"a": ["b", "c"], "b": ["a", "c"], "c": ["a", "b", "d"], "d": ["c"]}

    def con_costos(costo_ab: float, costo_cd: float) -> ProblemaGrafo:
        especiales = {frozenset("ab"): costo_ab, frozenset("cd"): costo_cd}
        return ProblemaGrafo(
            adyacencia={
                nodo: {v: especiales.get(frozenset((nodo, v)), 1.0) for v in vecinos}
                for nodo, vecinos in adyacencia.items()
            },
            dirigido=False,
            ponderado=True,
            tipo="grafo",
        )

    unitario = calcular_layout(con_costos(1.0, 1.0))
    assert calcular_layout(con_costos(-5.0, 100.0)) == unitario
    assert calcular_layout(con_costos(0.01, 1e6)) == unitario


def test_umbrales_de_detalle_son_los_del_diseno():
    assert MAX_NODOS_DETALLE == 150
    assert MAX_CELDAS_NUMEROS == 400


def test_layout_spring_hasta_150_nodos_y_circular_desde_151(monkeypatch):
    llamadas = []
    original = nx.spring_layout

    def espia(*args, **kwargs):
        llamadas.append(kwargs.get("seed"))
        return original(*args, **kwargs)

    monkeypatch.setattr(nx, "spring_layout", espia)

    calcular_layout(_ciclo(MAX_NODOS_DETALLE))
    assert llamadas == [42]

    layout = calcular_layout(_ciclo(MAX_NODOS_DETALLE + 1))
    assert llamadas == [42]  # no se volvió a llamar
    radios = [math.hypot(x, y) for x, y in layout.values()]
    assert radios == pytest.approx([1.0] * (MAX_NODOS_DETALLE + 1))


# ---------------------------------------------------------------------------
# dibujar_grafo
# ---------------------------------------------------------------------------


def test_dibujar_sin_resultado():
    fig_grafo = dibujar_grafo(_problema("grafo_lista.json"))
    fig_laberinto = dibujar_laberinto(_problema("laberinto_clase.json"))
    assert isinstance(fig_grafo, Figure)
    assert isinstance(fig_laberinto, Figure)
    _renderizar(fig_grafo)
    _renderizar(fig_laberinto)
    plt.close(fig_grafo)
    plt.close(fig_laberinto)


def test_dibujar_grafo_etiqueta_visita():
    p = _problema("grafo_lista.json")
    fig = dibujar_grafo(p, _bfs(p, "A", "H"), "A", "H")
    assert any("visita=1" in texto for texto in _textos(fig))
    plt.close(fig)


def test_dibujar_grafo_visita_es_la_posicion_en_el_orden_de_expansion_mas_uno():
    p = _problema("grafo_lista.json")
    resultado = _bfs(p, "A", "H")
    assert resultado.orden_expansion == ["A", "B", "C", "D", "E", "F", "G", "H"]
    fig = dibujar_grafo(p, resultado, "A", "H")
    assert sorted(_textos(fig)) == sorted(
        f"{nodo}\nvisita={i}" for i, nodo in enumerate(resultado.orden_expansion, start=1)
    )


def test_dibujar_grafo_nodo_no_expandido_solo_lleva_su_nombre():
    p = _problema("grafo_lista.json")
    resultado = _resultado(ruta=["A"], orden=["A"], encontrada=True)
    fig = dibujar_grafo(p, resultado, "A", "H")
    assert "A\nvisita=1" in _textos(fig)
    assert "B" in _textos(fig)


def test_dibujar_grafo_una_sola_coleccion_con_un_color_por_nodo():
    p = _problema("grafo_lista.json")
    fig = dibujar_grafo(p, _bfs(p, "A", "H"), "A", "H")
    ax = fig.axes[0]
    assert len(fig.axes) == 1
    assert sum(isinstance(c, PathCollection) for c in ax.collections) == 1
    assert isinstance(ax.collections[0], PathCollection)
    assert len(ax.collections[0].get_facecolor()) == len(p.adyacencia)
    assert len(ax.collections[0].get_offsets()) == len(p.adyacencia)


def test_dibujar_grafo_sin_resultado_tambien_tiene_una_coleccion_con_un_color_por_nodo():
    p = _problema("grafo_lista.json")
    fig = dibujar_grafo(p)
    assert len(fig.axes[0].collections[0].get_facecolor()) == 8


def test_dibujar_grafo_colores_de_inicio_objetivo_ruta_y_resto():
    p = _problema("grafo_lista.json")
    resultado = _bfs(p, "A", "H")
    assert resultado.ruta == ["A", "B", "E", "H"]
    fig = dibujar_grafo(p, resultado, "A", "H")
    nodos = list(p.adyacencia)  # el orden de las colecciones es el de adyacencia
    assert _es_color(_color_de_nodo(fig, nodos, "A"), COLOR_INICIO)
    assert _es_color(_color_de_nodo(fig, nodos, "H"), COLOR_OBJETIVO)
    assert _es_color(_color_de_nodo(fig, nodos, "B"), COLOR_RUTA)
    assert _es_color(_color_de_nodo(fig, nodos, "E"), COLOR_RUTA)
    for nodo in ("C", "D", "F", "G"):
        assert _es_color(_color_de_nodo(fig, nodos, nodo), COLOR_NODO)
    # Inicio, objetivo y resto de la ruta son tres colores distintos.
    assert len({COLOR_INICIO, COLOR_OBJETIVO, COLOR_RUTA, COLOR_NODO}) == 4


def test_dibujar_grafo_inicio_y_objetivo_salen_del_problema_si_no_se_pasan():
    p = _problema("grafo_extendido.json")  # inicio A, objetivo H
    fig = dibujar_grafo(p)
    nodos = list(p.adyacencia)
    assert _es_color(_color_de_nodo(fig, nodos, "A"), COLOR_INICIO)
    assert _es_color(_color_de_nodo(fig, nodos, "H"), COLOR_OBJETIVO)
    assert _es_color(_color_de_nodo(fig, nodos, "C"), COLOR_NODO)


def test_dibujar_grafo_ruta_en_rojo_en_aristas_y_nodos():
    p = _problema("grafo_lista.json")
    fig = dibujar_grafo(p, _bfs(p, "A", "H"), "A", "H")
    colecciones = [c for c in fig.axes[0].collections if isinstance(c, LineCollection)]
    rojas = [c for c in colecciones if _es_color(c.get_edgecolor()[0], COLOR_RUTA)]
    assert len(rojas) == 1
    assert len(rojas[0].get_segments()) == 3  # A-B, B-E, E-H
    resto = [c for c in colecciones if c not in rojas]
    assert sum(len(c.get_segments()) for c in resto) == 10 - 3  # 10 aristas en total


def test_dibujar_grafo_no_dirigido_sin_flechas_y_dirigido_con_flechas():
    no_dirigido = dibujar_grafo(_problema("grafo_lista.json"))
    assert not [p for p in no_dirigido.axes[0].patches if isinstance(p, FancyArrowPatch)]

    dirigido = dibujar_grafo(_problema("arbol_dirigido.json"))
    flechas = [p for p in dirigido.axes[0].patches if isinstance(p, FancyArrowPatch)]
    assert len(flechas) == 3  # x0->x1, x0->x2, x1->x3


def test_dibujar_grafo_dirigido_con_ruta_dibuja_cada_arista_una_vez():
    p = _problema("arbol_dirigido.json")
    fig = dibujar_grafo(p, _bfs(p, "x0", "x3"), "x0", "x3")
    flechas = [a for a in fig.axes[0].patches if isinstance(a, FancyArrowPatch)]
    assert len(flechas) == 3
    rojas = [a for a in flechas if _es_color(a.get_edgecolor(), COLOR_RUTA)]
    assert len(rojas) == 2  # x0->x1 y x1->x3


def test_dibujar_grafo_costos_sin_decimales_sobrantes():
    p = ProblemaGrafo(
        adyacencia={"a": {"b": 2.0, "c": 2.5}, "b": {"c": 10.0}, "c": {}},
        dirigido=True,
        ponderado=True,
        tipo="grafo",
    )
    textos = set(_textos(dibujar_grafo(p)))
    assert {"2", "2.5", "10"} <= textos
    assert not any(texto.endswith(".0") for texto in textos)


def test_dibujar_grafo_sin_ponderar_no_muestra_costos():
    p = _problema("grafo_lista.json")
    assert sorted(_textos(dibujar_grafo(p))) == sorted(p.adyacencia)


def test_dibujar_grafo_costos_de_un_ejemplo_ponderado():
    p = _problema("grafo_costos.json")
    textos = _textos(dibujar_grafo(p))
    nodos = set(p.adyacencia)
    costos = [t for t in textos if t not in nodos]
    assert len(costos) == 10  # una por arista no dirigida
    assert {"1", "2", "3", "4", "5", "7"} <= set(costos)
    assert not any(t.endswith(".0") for t in textos)


def test_dibujar_grafo_h_en_los_nodos_si_hay_heuristica():
    p = _problema("grafo_extendido.json")
    textos = _textos(dibujar_grafo(p, _bfs(p, "A", "H"), "A", "H"))
    assert "A\nvisita=1\nh=8" in textos
    assert "H\nvisita=8\nh=0" in textos
    assert not any(texto.endswith(".0") for texto in textos)


def test_dibujar_grafo_h_con_decimales_y_sin_resultado():
    p = _grafo({"a": ["b"], "b": []}, objetivo="b")
    p.heuristica = Heuristica("b", {"a": 1.5, "b": 0.0})
    assert {"a\nh=1.5", "b\nh=0"} <= set(_textos(dibujar_grafo(p)))


def test_dibujar_grafo_h_solo_si_vale_para_el_objetivo_que_se_dibuja():
    p = _problema("grafo_extendido.json")  # h declarada hacia H
    textos = _textos(dibujar_grafo(p, None, "A", "G"))
    assert not any("h=" in texto for texto in textos)


def test_dibujar_grafo_no_usa_pyplot_ni_deja_figuras_abiertas():
    antes = plt.get_fignums()
    p = _problema("grafo_lista.json")
    fig = dibujar_grafo(p, _bfs(p, "A", "H"))
    fig_lab = dibujar_laberinto(_problema("laberinto_clase.json"))
    assert plt.get_fignums() == antes
    assert fig is not fig_lab and fig.axes[0] is not fig_lab.axes[0]


def test_dibujar_grafo_hasta_150_nodos_con_etiquetas_y_desde_151_sin_ellas():
    p = _cadena(MAX_NODOS_DETALLE)
    fig = dibujar_grafo(p, _bfs(p, "n0", f"n{MAX_NODOS_DETALLE - 1}"))
    assert len(_textos(fig)) == MAX_NODOS_DETALLE
    assert "n0\nvisita=1" in _textos(fig)

    p = _cadena(MAX_NODOS_DETALLE + 1)
    fig = dibujar_grafo(p, _bfs(p, "n0", f"n{MAX_NODOS_DETALLE}"))
    assert _textos(fig) == []
    assert not [a for a in fig.axes[0].patches if isinstance(a, FancyArrowPatch)]


def test_dibujar_grafo_grande_omite_costos_y_h_pero_conserva_la_ruta_en_rojo():
    n = MAX_NODOS_DETALLE + 10
    p = ProblemaGrafo(
        adyacencia={f"n{i}": ({f"n{i + 1}": 3.0} if i < n - 1 else {}) for i in range(n)},
        dirigido=True,
        ponderado=True,
        tipo="grafo",
        heuristica=Heuristica(f"n{n - 1}", {f"n{i}": float(n - i) for i in range(n)}),
    )
    fig = dibujar_grafo(p, _bfs(p, "n0", f"n{n - 1}"), "n0", f"n{n - 1}")
    assert _textos(fig) == []
    nodos = list(p.adyacencia)
    assert _es_color(_color_de_nodo(fig, nodos, "n5"), COLOR_RUTA)
    assert _es_color(_color_de_nodo(fig, nodos, "n0"), COLOR_INICIO)
    rojas = [
        c for c in fig.axes[0].collections
        if isinstance(c, LineCollection) and _es_color(c.get_edgecolor()[0], COLOR_RUTA)
    ]
    assert len(rojas) == 1 and len(rojas[0].get_segments()) == n - 1


def test_dibujar_grafo_con_muchas_aristas_omite_flechas_y_costos_pero_no_falla():
    n = 40  # 40 nodos, pero 1560 aristas dirigidas
    p = ProblemaGrafo(
        adyacencia={f"n{i}": {f"n{j}": 1.5 for j in range(n) if j != i} for i in range(n)},
        dirigido=True,
        ponderado=True,
        tipo="grafo",
    )
    fig = dibujar_grafo(p, _bfs(p, "n0", "n39"))
    assert len(_textos(fig)) == n  # solo nombres y visitas, ni un costo
    assert not [a for a in fig.axes[0].patches if isinstance(a, FancyArrowPatch)]
    _renderizar(fig)


def test_grafo_grande_se_dibuja_rapido():
    p = _cadena(2000)
    resultado = _bfs(p, "n0", "n1999")
    assert resultado.encontrada and len(resultado.ruta) == 2000
    inicio = time.perf_counter()
    fig = dibujar_grafo(p, resultado, "n0", "n1999")
    _renderizar(fig)
    assert time.perf_counter() - inicio < 10
    assert not any("visita=" in texto for texto in _textos(fig))
    assert len(fig.axes[0].collections[0].get_facecolor()) == 2000
    plt.close(fig)


def test_dibujar_grafo_vacio_no_falla():
    fig = dibujar_grafo(_grafo({}), _resultado(), "a", "b")
    assert isinstance(fig, Figure)
    _renderizar(fig)


def test_dibujar_grafo_de_un_solo_nodo_y_con_autociclo():
    solo = dibujar_grafo(_grafo({"a": []}), _resultado(ruta=["a"], orden=["a"], encontrada=True))
    _renderizar(solo)
    assert "a\nvisita=1" in _textos(solo)

    lazo = ProblemaGrafo({"a": {"a": 4.0, "b": 1.0}, "b": {}}, True, True, "grafo")
    _renderizar(dibujar_grafo(lazo, _bfs(lazo, "a", "b")))
    no_dirigido = ProblemaGrafo({"a": {"a": 4.0, "b": 1.0}, "b": {"a": 1.0}}, False, True, "grafo")
    _renderizar(dibujar_grafo(no_dirigido))


def test_dibujar_grafo_destino_que_no_es_llave_se_dibuja():
    p = _grafo({"a": ["b", "c"]}, tipo="arbol")
    fig = dibujar_grafo(p)
    assert len(fig.axes[0].collections[0].get_facecolor()) == 3
    _renderizar(fig)


@pytest.mark.parametrize("dirigido", [True, False])
@pytest.mark.parametrize("separacion", [0.0, 1e-9, 0.01])
def test_dibujar_grafo_ponderado_con_nodos_en_la_misma_posicion_o_muy_juntos(
    dirigido, separacion
):
    # nx.draw_networkx_edge_labels lanza ValueError con una arista de longitud casi cero.
    p = ProblemaGrafo(
        adyacencia={"a": {"b": 2.0, "c": 7.5}, "b": {"a": 2.0}, "c": {"a": 7.5}},
        dirigido=dirigido,
        ponderado=True,
        tipo="grafo",
        posiciones={"a": (0.0, 0.0), "b": (separacion, 0.0), "c": (3.0, 1.0)},
    )
    fig = dibujar_grafo(p, _bfs(p, "a", "c"))
    assert {"2", "7.5"} <= set(_textos(fig))
    _renderizar(fig)


def test_dibujar_grafo_costos_sobre_el_punto_medio_de_cada_arista():
    p = ProblemaGrafo(
        adyacencia={"a": {"b": 4.0}, "b": {}},
        dirigido=False,
        ponderado=True,
        tipo="grafo",
        posiciones={"a": (0.0, 0.0), "b": (4.0, 2.0)},
    )
    fig = dibujar_grafo(p)
    (costo,) = [t for t in fig.axes[0].texts if t.get_text() == "4"]
    assert costo.get_position() == pytest.approx((2.0, 1.0))


def test_dibujar_grafo_costos_de_ida_y_vuelta_no_se_encinan():
    p = ProblemaGrafo(
        {"a": {"b": 2.0}, "b": {"a": 3.0}},
        dirigido=True,
        ponderado=True,
        tipo="grafo",
        posiciones={"a": (0.0, 0.0), "b": (4.0, 0.0)},
    )
    fig = dibujar_grafo(p)
    ida, vuelta = (
        next(t for t in fig.axes[0].texts if t.get_text() == costo).get_position()
        for costo in ("2", "3")
    )
    assert ida[0] == pytest.approx(vuelta[0], abs=0.2)  # los dos a mitad de camino
    assert abs(ida[1] - vuelta[1]) > 0.1  # pero en lados opuestos de la cuerda


def test_dibujar_grafo_dirigido_con_aristas_en_ambos_sentidos():
    p = ProblemaGrafo(
        {"a": {"b": 2.0}, "b": {"a": 3.0}}, dirigido=True, ponderado=True, tipo="grafo"
    )
    fig = dibujar_grafo(p)
    assert {"2", "3"} <= set(_textos(fig))
    _renderizar(fig)


@pytest.mark.parametrize(
    "resultado",
    [
        None,
        _resultado(),  # ruta None: no se encontró
        _resultado(ruta=[], encontrada=True),  # ruta vacía
        _resultado(ruta=["zzz"], orden=["zzz"]),  # nodo que no existe
        _resultado(ruta=["A", "H"], orden=["A", "H"], encontrada=True),  # saltos sin arista
        _resultado(ruta=["A", "zzz", "B"], orden=["A", "A", "B"]),  # nodo ajeno y repetido
        _resultado(ruta=[(0, 0), (0, 1)], orden=[(0, 0), (0, 1)]),  # resultado de un laberinto
        _resultado(ruta=[["A"], None, 5], orden=[["A"], None, {}]),  # basura sin hash
    ],
)
def test_dibujar_grafo_con_resultados_raros_no_falla(resultado):
    p = _problema("grafo_lista.json")
    fig = dibujar_grafo(p, resultado, "A", "H")
    assert len(fig.axes[0].collections[0].get_facecolor()) == 8
    _renderizar(fig)


@pytest.mark.parametrize(
    "inicio, objetivo",
    [("zzz", "H"), ("A", "zzz"), ("yyy", "zzz"), (5, ["A"]), (("A", "B"), {}), (None, None)],
)
def test_dibujar_grafo_con_inicio_u_objetivo_que_no_existen_no_falla(inicio, objetivo):
    p = _problema("grafo_extendido.json")
    fig = dibujar_grafo(p, _bfs(p, "A", "H"), inicio, objetivo)
    assert len(fig.axes[0].collections[0].get_facecolor()) == 8
    _renderizar(fig)


def test_dibujar_grafo_inicio_igual_a_objetivo():
    p = _problema("grafo_lista.json")
    fig = dibujar_grafo(p, _bfs(p, "A", "A"), "A", "A")
    assert _es_color(_color_de_nodo(fig, list(p.adyacencia), "A"), COLOR_INICIO)


def test_dibujar_grafo_ruta_que_pasa_dos_veces_por_un_nodo_no_falla():
    p = _problema("grafo_lista.json")
    fig = dibujar_grafo(p, _resultado(ruta=["A", "B", "A", "C"], encontrada=True), "A", "C")
    _renderizar(fig)


# ---------------------------------------------------------------------------
# dibujar_laberinto
# ---------------------------------------------------------------------------


def test_dibujar_laberinto_sin_numeros_si_es_grande():
    p = _libre(60, 60)
    resultado = _resultado_laberinto(p)
    assert resultado.encontrada and len(resultado.orden_expansion) > 3000
    inicio = time.perf_counter()
    fig = dibujar_laberinto(p, resultado)
    _renderizar(fig)
    assert time.perf_counter() - inicio < 5
    assert len(fig.axes[0].texts) == 0
    plt.close(fig)


def test_dibujar_laberinto_numeros_de_orden_hasta_400_celdas_y_no_mas():
    justo = _libre(20, 20)
    assert 20 * 20 == MAX_CELDAS_NUMEROS
    fig = dibujar_laberinto(justo, _resultado_laberinto(justo))
    assert len(fig.axes[0].texts) > 0

    pasado = _libre(20, 21)
    fig = dibujar_laberinto(pasado, _resultado_laberinto(pasado))
    assert len(fig.axes[0].texts) == 0


def test_dibujar_laberinto_numero_es_posicion_en_el_orden_de_expansion_mas_uno():
    p = _problema("laberinto_clase.json")
    resultado = _resultado_laberinto(p)
    fig = dibujar_laberinto(p, resultado)
    en_celda = {
        (round(t.get_position()[1]), round(t.get_position()[0])): t.get_text()
        for t in fig.axes[0].texts
    }
    assert len(en_celda) == len(fig.axes[0].texts) == len(resultado.orden_expansion)
    for numero, celda in enumerate(resultado.orden_expansion, start=1):
        assert en_celda[celda] == str(numero)
    assert en_celda[(0, 0)] == "1"


def test_dibujar_laberinto_colores():
    p = _problema("laberinto_clase.json")
    resultado = _resultado_laberinto(p)
    assert resultado.encontrada
    fig = dibujar_laberinto(p, resultado)
    assert _es_color(_color_de_celda(fig, 0, 0), COLOR_INICIO)
    assert _es_color(_color_de_celda(fig, 9, 11), COLOR_OBJETIVO)
    assert _es_color(_color_de_celda(fig, 0, 4), COLOR_PARED)  # (0, 4) es pared
    intermedia = resultado.ruta[len(resultado.ruta) // 2]
    assert _es_color(_color_de_celda(fig, *intermedia), COLOR_RUTA)
    en_ruta = set(resultado.ruta)
    expandida = next(c for c in resultado.orden_expansion if c not in en_ruta)
    assert _es_color(_color_de_celda(fig, *expandida), COLOR_VISITADO)
    intacta = next(
        (i, j)
        for i, fila in enumerate(p.matriz)
        for j, v in enumerate(fila)
        if v == 0 and (i, j) not in set(resultado.orden_expansion)
    )
    assert _es_color(_color_de_celda(fig, *intacta), "white")


def test_dibujar_laberinto_inicio_y_objetivo_salen_del_problema_si_no_se_pasan():
    p = _problema("laberinto_clase.json")
    fig = dibujar_laberinto(p)
    assert _es_color(_color_de_celda(fig, 0, 0), COLOR_INICIO)
    assert _es_color(_color_de_celda(fig, 9, 11), COLOR_OBJETIVO)
    assert len(fig.axes[0].texts) == 0  # sin resultado no hay números


def test_dibujar_laberinto_argumentos_mandan_sobre_el_problema():
    p = _problema("laberinto_clase.json")
    fig = dibujar_laberinto(p, None, (1, 0), (8, 0))
    assert _es_color(_color_de_celda(fig, 1, 0), COLOR_INICIO)
    assert _es_color(_color_de_celda(fig, 8, 0), COLOR_OBJETIVO)
    assert not _es_color(_color_de_celda(fig, 0, 0), COLOR_INICIO)


def test_dibujar_laberinto_inicio_igual_a_objetivo_se_pinta_de_inicio():
    p = _problema("laberinto_clase.json")
    fig = dibujar_laberinto(p, None, (2, 0), (2, 0))
    assert _es_color(_color_de_celda(fig, 2, 0), COLOR_INICIO)


def test_dibujar_laberinto_usa_una_imagen_y_una_figura_sin_pyplot():
    antes = plt.get_fignums()
    fig = dibujar_laberinto(_problema("laberinto_clase.json"))
    assert len(fig.axes) == 1 and len(fig.axes[0].images) == 1
    assert np.asarray(fig.axes[0].images[0].get_array()).shape == (10, 12)
    assert plt.get_fignums() == antes


@pytest.mark.parametrize(
    "resultado",
    [
        None,
        _resultado(),
        _resultado(ruta=[], encontrada=True),
        _resultado(ruta=[(0, 0), (99, 99), (-1, 0)], orden=[(99, 99), (-5, -5)]),  # fuera
        _resultado(ruta=["A", "B"], orden=["A"]),  # nombres de un grafo
        _resultado(ruta=[(0, 0, 0), (1.5, 2), None, [0, 1], (True, False)], orden=[{}, [[0]], 7]),
        _resultado(ruta=[(1, 1), (1, 1)], orden=[(1, 1), (1, 1)]),  # repetidos
    ],
)
def test_dibujar_laberinto_con_resultados_raros_no_falla(resultado):
    p = _problema("laberinto_clase.json")
    fig = dibujar_laberinto(p, resultado)
    _renderizar(fig)


@pytest.mark.parametrize(
    "inicio, objetivo",
    [((99, 99), (0, 0)), ((0, 0), (-1, 5)), (None, None), ("A", ["x"]), ((1, 2, 3), 5)],
)
def test_dibujar_laberinto_con_inicio_u_objetivo_fuera_de_la_matriz_no_falla(inicio, objetivo):
    p = _problema("laberinto_clase.json")
    fig = dibujar_laberinto(p, _resultado_laberinto(p), inicio, objetivo)
    _renderizar(fig)


@pytest.mark.parametrize(
    "matriz",
    [
        [],
        [[]],
        [[], []],
        [[0]],
        [[1]],
        [[0, 1, 0], [0]],  # filas de distinto largo
        [[0, "x", None, 2.5, True]],  # valores que no son 0 ni 1
    ],
)
def test_dibujar_laberinto_con_matrices_raras_no_falla(matriz):
    p = ProblemaLaberinto(matriz=matriz, inicio=(0, 0), objetivo=(0, 0))
    fig = dibujar_laberinto(p, _resultado(ruta=[(0, 0)], orden=[(0, 0)], encontrada=True))
    assert isinstance(fig, Figure)
    _renderizar(fig)


def test_dibujar_laberinto_pared_y_valores_raros_se_pintan_de_pared():
    p = ProblemaLaberinto(matriz=[[0, 1, 2, 0], [0]], inicio=(0, 0), objetivo=(0, 3))
    fig = dibujar_laberinto(p)
    assert _es_color(_color_de_celda(fig, 0, 1), COLOR_PARED)
    assert _es_color(_color_de_celda(fig, 0, 2), COLOR_PARED)
    assert _es_color(_color_de_celda(fig, 1, 2), COLOR_PARED)  # fuera de la fila corta
    assert _es_color(_color_de_celda(fig, 1, 0), "white")


def test_dibujar_laberinto_sin_inicio_ni_objetivo_en_ningun_lado():
    p = _problema("laberinto_notas.json")  # el archivo no declara inicio ni objetivo
    assert p.inicio is None and p.objetivo is None
    fig = dibujar_laberinto(p)
    assert len(fig.axes) == 1
    assert not _es_color(_color_de_celda(fig, 0, 0), COLOR_INICIO)
    _renderizar(fig)


# ---------------------------------------------------------------------------
# Texto de usuario: el ``$`` de un nombre o un costo no debe activar mathtext
# ---------------------------------------------------------------------------

# Nombres y valores que matplotlib podría interpretar (``$...$`` es matemática).
TEXTOS_HOSTILES = [
    r"$\foo$", "$", "$$", "a$b$c", r"\$", r"\\$", "a$b", "$x$", "%", "_", "^", "{", "}",
    "a_b^c", r"\n", "$a$ y $b$",
]


@pytest.mark.parametrize("texto", TEXTOS_HOSTILES)
def test_dibujar_grafo_nombre_con_dolar_se_renderiza_como_st_pyplot(texto):
    p = _grafo({texto: ["b"], "b": []}, objetivo="b")
    fig = dibujar_grafo(p, _bfs(p, texto, "b"), texto, "b")
    _renderizar(fig)  # savefig: lo que hace st.pyplot


@pytest.mark.parametrize("texto", TEXTOS_HOSTILES)
def test_dibujar_grafo_costo_con_dolar_se_renderiza(texto):
    for dirigido in (True, False):
        p = ProblemaGrafo({"a": {"b": texto}, "b": {}}, dirigido, True, "grafo")
        fig = dibujar_grafo(p)
        assert len(fig.axes[0].texts) == 3  # dos nombres y un costo
        _renderizar(fig)


@pytest.mark.parametrize("texto", TEXTOS_HOSTILES)
def test_dibujar_grafo_h_con_dolar_se_renderiza(texto):
    p = _grafo({"a": ["b"], "b": []}, objetivo="b")
    p.heuristica = Heuristica("b", {"a": texto, "b": 0.0})
    _renderizar(dibujar_grafo(p))


def test_dibujar_grafo_dolar_en_nombre_de_un_archivo_cargado():
    # El caso del informe de revisión: pasa la carga sin incidencias y debe poder dibujarse.
    p = _problema("grafo_lista.json")
    p.adyacencia = {r"$\foo$": {"B": 1.0}, "B": {}}
    _renderizar(dibujar_grafo(p, _resultado(ruta=[r"$\foo$", "B"], orden=[r"$\foo$"])))


def _extension(fig: Figure, texto) -> tuple[float, float]:
    return texto.get_window_extent(fig.canvas.get_renderer()).size


@pytest.mark.parametrize("texto", TEXTOS_HOSTILES)
def test_el_texto_que_se_ve_es_el_nombre_original(texto):
    """Lo dibujado mide lo mismo que el nombre tal cual, sin interpretar (``parse_math=False``):
    ``a$b$c`` no sale como ``a`` + ``b`` en cursiva matemática + ``c``, ni con barras de más."""
    p = _grafo({texto: [], "otro": []})
    fig = dibujar_grafo(p)
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    dibujado = next(t for t in fig.axes[0].texts if t.get_text() == estilo.texto_seguro(texto))
    original = fig.text(0.5, 0.5, texto, fontsize=dibujado.get_fontsize(), parse_math=False)
    assert _extension(fig, dibujado) == pytest.approx(_extension(fig, original))


def test_texto_seguro_escapa_cada_dolar_y_no_toca_el_resto():
    assert estilo.texto_seguro("a$b") == "a\\$b"
    assert estilo.texto_seguro("$$") == "\\$\\$"
    for texto in ("", "A", "n_1", "x^2", "100%", "{a}", "a\\b", "visita=3\nh=2"):
        assert estilo.texto_seguro(texto) == texto


def test_texto_seguro_con_lo_que_no_es_texto():
    assert estilo.texto_seguro(5) == "5"
    assert estilo.texto_seguro(None) == "None"


# ``Patch`` es donde la leyenda recibe su texto (``fig.legend`` solo recibe las muestras).
_LLAMADAS_CON_TEXTO = {
    "text", "set_title", "suptitle", "annotate", "Patch", "draw_networkx_labels",
    "draw_networkx_edge_labels", "set_xticklabels", "set_ylabel", "set_xlabel", "set_label",
}


def test_todo_texto_que_llega_a_matplotlib_pasa_por_texto_seguro():
    """Guarda contra un ``ax.text``, título, leyenda o etiqueta nuevos que se olviden de
    ``texto_seguro``: cada llamada que crea un texto debe nombrarla entre sus argumentos."""
    encontradas, sin_proteger = [], []
    for modulo in (modulo_grafo, modulo_laberinto, modulo_comparativa, modulo_optimizacion, estilo):
        arbol = ast.parse(Path(modulo.__file__).read_text(encoding="utf-8"))
        for nodo in ast.walk(arbol):
            if not isinstance(nodo, ast.Call):
                continue
            funcion = nodo.func
            nombre = getattr(funcion, "attr", None) or getattr(funcion, "id", "")
            if nombre not in _LLAMADAS_CON_TEXTO:
                continue
            encontradas.append((modulo.__name__, nombre, nodo.lineno))
            usa_helper = any(
                isinstance(parte, ast.Name) and parte.id == "texto_seguro"
                for parte in ast.walk(nodo)
            )
            if not usa_helper:
                sin_proteger.append((modulo.__name__, nombre, nodo.lineno))
    assert len(encontradas) >= 6  # que la prueba no pase por no encontrar nada
    assert not sin_proteger


# ---------------------------------------------------------------------------
# Capas muy pobladas (árbol binario completo): nada se encima
# ---------------------------------------------------------------------------


def _arbol_binario(nodos: int) -> ProblemaGrafo:
    """Árbol binario completo (por niveles) de ``nodos`` nodos n0, n1, ..."""
    return _grafo(
        {
            f"n{i}": [f"n{hijo}" for hijo in (2 * i + 1, 2 * i + 2) if hijo < nodos]
            for i in range(nodos)
        },
        tipo="arbol",
    )


def _geometria_de_nodos(fig: Figure) -> tuple[float, float]:
    """(diámetro del nodo con su borde, paso vertical entre vecinos de una capa), ambos en
    unidades de datos y con el tamaño final de la figura."""
    ax = fig.axes[0]
    nodos = ax.collections[0]
    alto_en_puntos = ax.get_position().height * fig.get_figheight() * 72
    ymin, ymax = ax.get_ylim()
    datos_por_punto = (ymax - ymin) / alto_en_puntos
    diametro = math.sqrt(max(nodos.get_sizes())) + max(nodos.get_linewidths())
    capas: dict[float, list[float]] = {}
    for x, y in nodos.get_offsets():
        capas.setdefault(round(float(x), 6), []).append(float(y))
    paso = min(
        b - a for ys in capas.values() if len(ys) > 1 for a, b in zip(sorted(ys), sorted(ys)[1:])
    )
    return diametro * datos_por_punto, paso


@pytest.mark.parametrize("nodos", [31, 63, 127])
def test_arbol_binario_el_diametro_de_los_nodos_cabe_en_el_paso_de_la_capa(nodos):
    p = _arbol_binario(nodos)
    fig = dibujar_grafo(p, _bfs(p, "n0", f"n{nodos - 1}"))
    diametro, paso = _geometria_de_nodos(fig)
    assert diametro < paso  # hay hueco entre un nodo y el siguiente de su capa


@pytest.mark.parametrize("nodos", [31, 63])
def test_arbol_binario_las_etiquetas_no_se_encimen(nodos):
    p = _arbol_binario(nodos)
    fig = dibujar_grafo(p, _bfs(p, "n0", f"n{nodos - 1}"))
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    cajas = [t.get_window_extent(fig.canvas.get_renderer()) for t in fig.axes[0].texts]
    assert len(cajas) == nodos
    encimadas = [
        (a, b) for i, a in enumerate(cajas) for b in cajas[i + 1:] if a.overlaps(b)
    ]
    assert encimadas == []


@pytest.mark.parametrize("nodos", [31, 63])
def test_arbol_binario_con_h_las_etiquetas_de_tres_lineas_no_se_encimen(nodos):
    p = _arbol_binario(nodos)
    p.heuristica = Heuristica(f"n{nodos - 1}", {f"n{i}": float(nodos - i) for i in range(nodos)})
    fig = dibujar_grafo(p, _bfs(p, "n0", f"n{nodos - 1}"))
    assert "n3\nvisita=4\nh=" in "".join(_textos(fig))
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    cajas = [t.get_window_extent(fig.canvas.get_renderer()) for t in fig.axes[0].texts]
    assert not [(a, b) for i, a in enumerate(cajas) for b in cajas[i + 1:] if a.overlaps(b)]


@pytest.mark.parametrize("nodos", [31, 63])
def test_arbol_binario_conserva_el_texto_de_las_etiquetas(nodos):
    p = _arbol_binario(nodos)
    resultado = _bfs(p, "n0", f"n{nodos - 1}")
    textos = _textos(dibujar_grafo(p, resultado))
    assert "n0\nvisita=1" in textos
    assert f"n{nodos - 1}\nvisita={nodos}" in textos


def test_arbol_binario_de_2047_nodos_se_dibuja_rapido_y_con_nodos_diminutos():
    p = _arbol_binario(2047)  # capa de 1024 nodos: el paso entre vecinos es menor que 1 punto
    resultado = _bfs(p, "n0", "n2046")
    inicio = time.perf_counter()
    fig = dibujar_grafo(p, resultado)
    _renderizar(fig)
    assert time.perf_counter() - inicio < 10
    tamano = fig.axes[0].collections[0].get_sizes()[0]
    assert modulo_grafo.TAMANO_MINIMO <= tamano < 20000 / 2047
    assert len(_textos(fig)) == 0 and len(fig.axes[0].collections[0].get_facecolor()) == 2047


def test_el_alto_de_la_figura_crece_con_la_capa_mas_poblada_y_tiene_tope():
    def alto(problema):
        return dibujar_grafo(problema).get_figheight()

    assert alto(_problema("arbol_dirigido.json")) == 7  # capas de 2 nodos: alto de siempre
    assert alto(_arbol_binario(15)) == 7
    assert 7 < alto(_arbol_binario(31)) < alto(_arbol_binario(63))
    assert alto(_arbol_binario(63)) <= 14
    assert alto(_arbol_binario(127)) == 14  # tope
    assert alto(_arbol_binario(2047)) == 14  # incluso con más de 150 nodos


def test_el_ancho_de_la_figura_y_los_layouts_sin_capas_no_cambian():
    assert dibujar_grafo(_arbol_binario(63)).get_figwidth() == 10
    for ejemplo in ("grafo_lista.json", "grafo_extendido.json", "grafo_costos.json"):
        assert tuple(dibujar_grafo(_problema(ejemplo)).get_size_inches()) == (10, 7)
    assert tuple(dibujar_grafo(_ciclo(100)).get_size_inches()) == (10, 7)


def test_los_nodos_de_un_grafo_sin_capas_conservan_su_tamano():
    # Sin capas el tamaño sale solo del número de nodos (8 nodos: 2600; 20 nodos: 2000).
    lista = dibujar_grafo(_problema("grafo_lista.json"))
    assert lista.axes[0].collections[0].get_sizes()[0] == 2600
    ciclo = dibujar_grafo(_ciclo(20))
    assert ciclo.axes[0].collections[0].get_sizes()[0] == 2000


def test_arbol_dirigido_pequeno_conserva_tamano_de_nodo_y_una_coleccion():
    fig = dibujar_grafo(_problema("arbol_dirigido.json"))
    assert fig.axes[0].collections[0].get_sizes()[0] == 2600
    assert sum(isinstance(c, PathCollection) for c in fig.axes[0].collections) == 1


# ---------------------------------------------------------------------------
# Desempeño de la comparativa: barras de costo, expansiones y tiempo
# ---------------------------------------------------------------------------

_TITULOS_DE_DESEMPENO = ["Costo", "Expansiones", "Tiempo (ms)"]


def _tabla_de_desempeno(algoritmos=("BFS", "DFS", "UCS", "Greedy", "A*")):
    """La tabla de la comparativa real de ``grafo_extendido.json`` (A a H)."""
    espacio = crear_espacio(cargar_ejemplo("grafo_extendido.json").problema)
    return tabla_comparativa(ejecutar_comparativa(espacio, "A", "H", list(algoritmos), 3))


def _barras(eje):
    """Las barras de un eje (``Rectangle``), de izquierda a derecha."""
    return sorted(eje.patches, key=lambda barra: barra.get_x())


def _etiquetas_de_x(eje):
    return [t.get_text() for t in eje.get_xticklabels()]


def test_dibujar_desempeno_devuelve_figura():
    tabla = _tabla_de_desempeno()
    fig = dibujar_desempeno(tabla)
    assert isinstance(fig, Figure)
    assert [eje.get_title() for eje in fig.axes] == _TITULOS_DE_DESEMPENO
    for eje, columna in zip(fig.axes, _TITULOS_DE_DESEMPENO):
        barras = _barras(eje)
        assert [b.get_height() for b in barras] == pytest.approx(tabla[columna].tolist())
        assert _etiquetas_de_x(eje) == tabla["Algoritmo"].tolist()
    # Cada barra lleva su valor escrito encima.
    costos = {t.get_text() for t in fig.axes[0].texts}
    assert costos == {"14", "9"}
    fig.savefig(io.BytesIO(), format="png")  # se puede dibujar sin avisos ni errores


def test_dibujar_desempeno_no_usa_pyplot_ni_deja_figuras_abiertas():
    antes = plt.get_fignums()
    dibujar_desempeno(_tabla_de_desempeno())
    assert plt.get_fignums() == antes


def test_dibujar_desempeno_un_algoritmo_tiene_el_mismo_color_en_las_tres_graficas():
    fig = dibujar_desempeno(_tabla_de_desempeno())
    nombres = ["BFS", "DFS", "UCS", "Greedy", "A*"]
    esperados = [mcolors.to_rgba(COLORES_ALGORITMO[nombre]) for nombre in nombres]
    for eje in fig.axes:
        assert [b.get_facecolor() for b in _barras(eje)] == esperados
    assert len(set(esperados)) == 5  # distintos entre sí


def test_dibujar_desempeno_un_algoritmo_desconocido_va_en_gris():
    tabla = _tabla_de_desempeno(["BFS"]).assign(Algoritmo="Mi algoritmo")
    fig = dibujar_desempeno(tabla)
    assert _barras(fig.axes[0])[0].get_facecolor() == mcolors.to_rgba(COLOR_ALGORITMO_DESCONOCIDO)


def test_dibujar_desempeno_sin_ruta_no_dibuja_la_barra_del_costo_y_lo_dice():
    tabla = _tabla_de_desempeno(["BFS", "UCS"])
    tabla.loc[1, ["Costo", "Pasos"]] = [float("nan"), pd.NA]
    tabla.loc[1, "¿Encontró ruta?"] = "No"
    fig = dibujar_desempeno(tabla)
    costo, expansiones, tiempo = fig.axes
    assert len(_barras(costo)) == 1 and len(_barras(expansiones)) == 2 and len(_barras(tiempo)) == 2
    assert {t.get_text() for t in costo.texts} == {"14", "sin ruta"}
    assert _etiquetas_de_x(costo) == ["BFS", "UCS"]  # el algoritmo sigue en el eje
    fig.savefig(io.BytesIO(), format="png")


def test_dibujar_desempeno_sin_tiempo_medido_lo_dice():
    tabla = _tabla_de_desempeno(["BFS", "DFS"])
    tabla["Tiempo (ms)"] = float("nan")
    fig = dibujar_desempeno(tabla)
    assert _barras(fig.axes[2]) == []
    assert [t.get_text() for t in fig.axes[2].texts] == ["sin medir", "sin medir"]
    fig.savefig(io.BytesIO(), format="png")


def test_dibujar_desempeno_con_todo_en_cero_no_avisa():
    tabla = _tabla_de_desempeno(["BFS", "DFS"])
    tabla["Costo"] = 0.0
    fig = dibujar_desempeno(tabla)
    bajo, alto = fig.axes[0].get_ylim()
    assert bajo == 0 and alto > 0  # un eje de altura cero no se dibuja bien
    fig.savefig(io.BytesIO(), format="png")


def test_dibujar_desempeno_sin_filas_dice_que_no_hay_nada_que_dibujar():
    vacia = tabla_comparativa([])
    fig = dibujar_desempeno(vacia)
    assert isinstance(fig, Figure)
    assert [t.get_text() for t in fig.axes[0].texts] == ["No hay resultados que dibujar."]
    fig.savefig(io.BytesIO(), format="png")


def test_dibujar_desempeno_pide_las_columnas_que_faltan():
    tabla = _tabla_de_desempeno().drop(columns=["Costo", "Tiempo (ms)"])
    with pytest.raises(ValueError, match="Costo, Tiempo \\(ms\\)"):
        dibujar_desempeno(tabla)


@pytest.mark.parametrize("nombre", ["Mi$alg$", "$\\foo$", "a_b^c"])
def test_dibujar_desempeno_nombre_con_caracteres_de_matplotlib(nombre):
    tabla = _tabla_de_desempeno(["BFS"]).assign(Algoritmo=nombre)
    fig = dibujar_desempeno(tabla)
    assert _etiquetas_de_x(fig.axes[0]) == [estilo.texto_seguro(nombre)]
    fig.savefig(io.BytesIO(), format="png")  # un "$\\foo$" sin proteger lanzaría ValueError


def test_dibujar_desempeno_con_muchos_algoritmos_gira_las_etiquetas():
    base = _tabla_de_desempeno(["BFS"])
    tabla = pd.concat([base.assign(Algoritmo=f"Algoritmo {i}") for i in range(9)], ignore_index=True)
    fig = dibujar_desempeno(tabla)
    assert all(len(_barras(eje)) == 9 for eje in fig.axes)
    assert fig.axes[0].get_xticklabels()[0].get_rotation() == 45
    fig.savefig(io.BytesIO(), format="png")


# ---------------------------------------------------------------------------
# "Sin camino" (manual §8.3, evidencia 1)
# ---------------------------------------------------------------------------


def test_un_grafo_sin_camino_lo_dice_en_la_figura():
    problema = _grafo({"A": ["B"], "B": [], "Z": []})
    sin_ruta = _bfs(problema, "A", "Z")
    assert not sin_ruta.encontrada
    titulo = dibujar_grafo(problema, sin_ruta, "A", "Z").axes[0].get_title()
    assert titulo == "Sin camino"
    con_ruta = _bfs(problema, "A", "B")
    assert dibujar_grafo(problema, con_ruta, "A", "B").axes[0].get_title() == ""
    assert dibujar_grafo(problema, None, "A", "Z").axes[0].get_title() == ""  # aún no se buscó


def test_un_laberinto_sin_camino_lo_dice_en_la_figura():
    problema = ProblemaLaberinto(matriz=[[0, 1, 0]], inicio=(0, 0), objetivo=(0, 2))
    sin_ruta = bfs(crear_espacio(problema), (0, 0), (0, 2), registrar=False)
    assert not sin_ruta.encontrada
    assert dibujar_laberinto(problema, sin_ruta, (0, 0), (0, 2)).axes[0].get_title() == "Sin camino"
    libre = ProblemaLaberinto(matriz=[[0, 0, 0]], inicio=(0, 0), objetivo=(0, 2))
    con_ruta = bfs(crear_espacio(libre), (0, 0), (0, 2), registrar=False)
    assert dibujar_laberinto(libre, con_ruta, (0, 0), (0, 2)).axes[0].get_title() == ""


def test_sin_camino_se_suma_al_aviso_de_tamano():
    grande = _grafo({f"n{i}": [] for i in range(MAX_NODOS_DETALLE + 1)})
    sin_ruta = _bfs(grande, "n0", "n1")
    titulo = dibujar_grafo(grande, sin_ruta, "n0", "n1").axes[0].get_title()
    assert titulo == f"Sin camino · {MAX_NODOS_DETALLE + 1} nodos: se omiten etiquetas, costos y h"
    _renderizar(dibujar_grafo(grande, sin_ruta, "n0", "n1"))


# ---------------------------------------------------------------------------
# Paso a paso: el estado de la búsqueda después de la iteración k
# ---------------------------------------------------------------------------


def _con_pasos(algoritmo: str, ejemplo: str, inicio, objetivo) -> tuple:
    from integradora.busqueda import ALGORITMOS

    problema = _problema(ejemplo)
    return problema, ALGORITMOS[algoritmo].funcion(crear_espacio(problema), inicio, objetivo)


def _colores_de_nodos(fig: Figure) -> list:
    return [tuple(color) for color in fig.axes[0].collections[0].get_facecolor()]


def test_el_color_del_nodo_actual_se_distingue_del_objetivo_y_de_lo_demas():
    colores = [
        estilo.COLOR_ACTUAL, estilo.COLOR_FRONTERA, estilo.COLOR_EXPLORADO, COLOR_OBJETIVO,
        COLOR_INICIO, COLOR_NODO,
    ]
    rgb = np.array([mcolors.to_rgb(c) for c in colores])
    for i in range(len(rgb)):
        for j in range(i + 1, len(rgb)):
            assert np.linalg.norm(rgb[i] - rgb[j]) > 0.25, (colores[i], colores[j])


def test_paso_pinta_nodo_actual():
    problema, res = _con_pasos("BFS", "grafo_lista.json", "A", "H")
    nodos = list(problema.adyacencia)
    paso = res.pasos[2]
    fig = dibujar_grafo(problema, res, "A", "H", paso=2)
    assert paso.actual == "C"
    assert _es_color(_color_de_nodo(fig, nodos, paso.actual), estilo.COLOR_ACTUAL)
    # La frontera va de amarillo y lo ya expandido, de verde; el resto, gris.
    assert paso.frontera_despues == ["D", "E", "F"]
    for nodo in paso.frontera_despues:
        assert _es_color(_color_de_nodo(fig, nodos, nodo), estilo.COLOR_FRONTERA), nodo
    assert _es_color(_color_de_nodo(fig, nodos, "B"), estilo.COLOR_EXPLORADO)  # ya se expandió
    assert _es_color(_color_de_nodo(fig, nodos, "G"), COLOR_NODO)  # aún sin tocar
    # El inicio y el objetivo conservan su color propio mientras no sean el nodo actual.
    assert _es_color(_color_de_nodo(fig, nodos, "A"), COLOR_INICIO)
    assert _es_color(_color_de_nodo(fig, nodos, "H"), COLOR_OBJETIVO)


def test_paso_en_el_objetivo_pinta_el_actual_aunque_sea_el_objetivo():
    problema, res = _con_pasos("BFS", "grafo_lista.json", "A", "H")
    nodos = list(problema.adyacencia)
    fig = dibujar_grafo(problema, res, "A", "H", paso=len(res.pasos) - 1)
    assert res.pasos[-1].actual == "H"
    assert _es_color(_color_de_nodo(fig, nodos, "H"), estilo.COLOR_ACTUAL)


def test_paso_con_frontera_de_costos_pinta_los_nodos_y_no_las_tuplas():
    problema, res = _con_pasos("UCS", "grafo_costos.json", "A", "H")
    assert isinstance(res.pasos[1].frontera_despues[0], tuple)  # (costo, nodo)
    nodos = list(problema.adyacencia)
    fig = dibujar_grafo(problema, res, "A", "H", paso=1)
    for _, nodo in res.pasos[1].frontera_despues:
        assert _es_color(_color_de_nodo(fig, nodos, nodo), estilo.COLOR_FRONTERA), nodo


def test_paso_oculta_la_ruta_y_los_numeros_de_visita_futuros():
    problema, res = _con_pasos("BFS", "grafo_lista.json", "A", "H")
    fig = dibujar_grafo(problema, res, "A", "H", paso=1)
    assert not any(_es_color(c, COLOR_RUTA) for c in _colores_de_nodos(fig))
    textos = " ".join(texto.get_text() for texto in fig.axes[0].texts)
    assert "visita=1" in textos and "visita=2" in textos
    assert "visita=3" not in textos
    leyenda = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"Actual", "Frontera", "Explorado"} <= set(leyenda)
    assert "Ruta" not in leyenda


def test_sin_paso_el_grafo_sigue_mostrando_la_ruta_completa():
    problema, res = _con_pasos("BFS", "grafo_lista.json", "A", "H")
    fig = dibujar_grafo(problema, res, "A", "H")
    assert any(_es_color(c, COLOR_RUTA) for c in _colores_de_nodos(fig))
    assert fig.legends[0].get_texts()[-1].get_text() == "Ruta"


def test_paso_fuera_de_rango_se_ajusta_al_primero_o_al_ultimo():
    problema, res = _con_pasos("BFS", "grafo_lista.json", "A", "H")
    assert _colores_de_nodos(dibujar_grafo(problema, res, "A", "H", paso=-7)) == _colores_de_nodos(
        dibujar_grafo(problema, res, "A", "H", paso=0)
    )
    ultimo = len(res.pasos) - 1
    assert _colores_de_nodos(dibujar_grafo(problema, res, "A", "H", paso=10**9)) == _colores_de_nodos(
        dibujar_grafo(problema, res, "A", "H", paso=ultimo)
    )


@pytest.mark.parametrize("paso", [3, "2", 1.5, None, True])
def test_paso_sin_resultado_o_sin_pasos_o_de_otro_tipo_no_cambia_el_dibujo(paso):
    problema = _problema("grafo_lista.json")
    base = _colores_de_nodos(dibujar_grafo(problema, None, "A", "H"))
    assert _colores_de_nodos(dibujar_grafo(problema, None, "A", "H", paso=paso)) == base
    sin_pasos = _bfs(problema, "A", "H")  # registrar=False: sin pasos
    assert sin_pasos.pasos == []
    sin_ruta = _colores_de_nodos(dibujar_grafo(problema, sin_pasos, "A", "H"))
    assert _colores_de_nodos(dibujar_grafo(problema, sin_pasos, "A", "H", paso=paso)) == sin_ruta


@pytest.mark.parametrize("paso", ["2", 1.5, True])
def test_paso_que_no_es_un_entero_se_ignora_y_dibuja_el_resultado_completo(paso):
    problema, res = _con_pasos("BFS", "grafo_lista.json", "A", "H")
    assert _colores_de_nodos(dibujar_grafo(problema, res, "A", "H", paso=paso)) == _colores_de_nodos(
        dibujar_grafo(problema, res, "A", "H")
    )


def test_paso_del_grafo_con_ciclo_dirigido_se_dibuja_en_todos_los_pasos():
    problema, res = _con_pasos("DFS", "grafo_dirigido_ciclo.json", "A", "E")
    for k in range(len(res.pasos)):
        fig = dibujar_grafo(problema, res, "A", "E", paso=k)
        _renderizar(fig)


def test_paso_del_laberinto_pinta_actual_frontera_y_explorado():
    problema, res = _con_pasos("BFS", "laberinto_con_salida.json", (0, 0), (4, 4))
    paso = res.pasos[2]
    assert paso.actual == (1, 1)
    fig = dibujar_laberinto(problema, res, (0, 0), (4, 4), paso=2)
    assert _es_color(_color_de_celda(fig, *paso.actual), estilo.COLOR_ACTUAL)
    assert paso.frontera_despues
    for celda in paso.frontera_despues:
        assert _es_color(_color_de_celda(fig, *celda), estilo.COLOR_FRONTERA), celda
    assert _es_color(_color_de_celda(fig, 0, 1), estilo.COLOR_EXPLORADO)  # ya se expandió
    assert _es_color(_color_de_celda(fig, 0, 0), COLOR_INICIO)
    assert _es_color(_color_de_celda(fig, 4, 4), COLOR_OBJETIVO)
    assert _es_color(_color_de_celda(fig, 0, 2), COLOR_PARED)
    assert _es_color(_color_de_celda(fig, 4, 0), estilo.COLOR_LIBRE)  # aún sin tocar


def test_paso_del_laberinto_con_frontera_de_costos_pinta_las_celdas():
    problema, res = _con_pasos("UCS", "laberinto_con_salida.json", (0, 0), (4, 4))
    paso = res.pasos[2]
    assert isinstance(paso.frontera_despues[0][1], tuple)  # (costo, celda)
    fig = dibujar_laberinto(problema, res, (0, 0), (4, 4), paso=2)
    for _, celda in paso.frontera_despues:
        assert _es_color(_color_de_celda(fig, *celda), estilo.COLOR_FRONTERA), celda


def test_paso_del_laberinto_oculta_ruta_y_numeros_futuros_y_acepta_limites():
    problema, res = _con_pasos("BFS", "laberinto_con_salida.json", (0, 0), (4, 4))
    fig = dibujar_laberinto(problema, res, (0, 0), (4, 4), paso=1)
    assert sorted(_textos(fig)) == ["1", "2"]  # solo lo expandido hasta ese paso
    for fila, columna in res.ruta[1:-1]:
        assert not _es_color(_color_de_celda(fig, fila, columna), COLOR_RUTA)
    leyenda = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"Actual", "Frontera", "Explorado"} <= set(leyenda) and "Ruta" not in leyenda
    for paso in (-4, 10**9, "2", True, None):
        _renderizar(dibujar_laberinto(problema, res, (0, 0), (4, 4), paso=paso))
    sin_resultado = dibujar_laberinto(problema, None, (0, 0), (4, 4), paso=3)
    assert sorted(set(np.asarray(sin_resultado.axes[0].images[0].get_array()).ravel())) == [0, 1, 4, 5]


def test_el_laberinto_sin_paso_sigue_mostrando_la_ruta_completa():
    problema, res = _con_pasos("BFS", "laberinto_con_salida.json", (0, 0), (4, 4))
    fig = dibujar_laberinto(problema, res, (0, 0), (4, 4))
    fila, columna = res.ruta[len(res.ruta) // 2]
    assert _es_color(_color_de_celda(fig, fila, columna), COLOR_RUTA)
