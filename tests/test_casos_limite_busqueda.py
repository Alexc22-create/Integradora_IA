"""Casos límite que debe cumplir todo algoritmo de búsqueda registrado.

Las pruebas se parametrizan sobre ``ALGORITMOS``: registrar un algoritmo nuevo añade
sus casos sin tocar este archivo.

Los algoritmos que necesitan heurística (Greedy y A*) solo corren los casos de
laberinto, que siempre tiene distancia Manhattan. Los grafos de estas pruebas no
declaran una heurística, así que esos algoritmos no podrían ejecutarse sobre ellos.
"""
import dataclasses
import random
import time
import tracemalloc

import networkx as nx
import pytest

from integradora.busqueda import ALGORITMOS, Algoritmo
from integradora.busqueda.bfs import bfs
from integradora.busqueda.resultado import (
    MAX_PASOS_REGISTRADOS,
    NOTA_SIN_RUTA,
    PREFIJO_TOPE_DE_PASOS,
    pasos_a_dataframe,
)
from tests.utiles import (
    con_tope,
    espacio_de_ejemplo,
    espacio_grafo,
    espacio_laberinto,
    nota_del_tope,
)


def _nombres(*, en_grafo: bool) -> list[str]:
    """Algoritmos registrados que pueden correr los casos de un grafo o los de un laberinto."""
    return [
        nombre
        for nombre, algoritmo in ALGORITMOS.items()
        if not (en_grafo and algoritmo.requiere_heuristica)
    ]


EN_GRAFO = _nombres(en_grafo=True)
EN_LABERINTO = _nombres(en_grafo=False)


def _correr(nombre, espacio, inicio, objetivo, **opciones):
    return ALGORITMOS[nombre].funcion(espacio, inicio, objetivo, **opciones)


def _es_ruta_valida(ruta, aristas) -> bool:
    """``ruta`` no repite nodos y cada par consecutivo es una arista de ``aristas``."""
    return len(set(ruta)) == len(ruta) and all(
        (origen, destino) in aristas for origen, destino in zip(ruta, ruta[1:])
    )


def test_los_algoritmos_con_heuristica_solo_corren_casos_de_laberinto(monkeypatch):
    # Las listas con las que se parametriza todo este archivo salen del registro real.
    assert EN_LABERINTO == list(ALGORITMOS)
    assert EN_GRAFO == [n for n, a in ALGORITMOS.items() if not a.requiere_heuristica]

    monkeypatch.setitem(ALGORITMOS, "FALSO", Algoritmo("FALSO", bfs, True))
    assert "FALSO" in _nombres(en_grafo=False)
    assert "FALSO" not in _nombres(en_grafo=True)
    # Los que no necesitan heurística siguen en las dos listas.
    assert set(_nombres(en_grafo=True)) == set(EN_GRAFO)
    assert set(_nombres(en_grafo=False)) == set(EN_LABERINTO) | {"FALSO"}


# --- contrato común: nombre, iteraciones y registro de pasos ---


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_el_resultado_lleva_el_nombre_del_algoritmo_registrado(nombre):
    res = _correr(nombre, espacio_laberinto([[0, 0], [0, 0]]), (0, 0), (1, 1))
    assert res.algoritmo == nombre == ALGORITMOS[nombre].nombre
    assert res.tiempo_s is None


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_iteraciones_desde_cero_sin_saltos(nombre):
    res = _correr(nombre, espacio_laberinto([[0, 0, 0], [0, 1, 0], [0, 0, 0]]), (0, 0), (2, 2))
    assert [paso.iteracion for paso in res.pasos] == list(range(len(res.pasos)))
    assert len(res.pasos) >= 1


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_sin_registrar_solo_omite_los_pasos(nombre):
    espacio = espacio_laberinto([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
    con_pasos = _correr(nombre, espacio, (0, 0), (2, 2))
    sin_pasos = _correr(nombre, espacio, (0, 0), (2, 2), registrar=False)
    assert con_pasos.pasos != []
    assert sin_pasos.pasos == []
    assert dataclasses.replace(con_pasos, pasos=[]) == sin_pasos


# --- inicio igual a objetivo, inalcanzable, laberintos mínimos ---


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_inicio_igual_objetivo(nombre):
    res = _correr(nombre, espacio_de_ejemplo("grafo_costos.json"), "C", "C")
    assert res.encontrada is True
    assert res.ruta == ["C"]
    assert res.costo == 0.0
    assert res.orden_expansion == ["C"]
    assert res.expansiones == 1


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_inalcanzable(nombre):
    res = _correr(nombre, espacio_grafo({"A": ["B"], "B": ["A"], "C": []}), "A", "C")
    assert res.encontrada is False
    assert res.ruta is None
    assert res.costo is None
    assert NOTA_SIN_RUTA in res.notas
    assert res.orden_expansion[0] == "A"
    assert "C" not in res.orden_expansion


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_laberinto_minimo(nombre):
    res = _correr(nombre, espacio_laberinto([[0]]), (0, 0), (0, 0))
    assert res.encontrada is True
    assert res.ruta == [(0, 0)]
    assert res.costo == 0.0
    assert res.orden_expansion == [(0, 0)]
    assert res.expansiones == 1

    # Dos celdas libres en diagonal: sin movimientos en diagonal no hay ruta.
    res = _correr(nombre, espacio_laberinto([[0, 1], [1, 0]]), (0, 0), (1, 1))
    assert res.encontrada is False
    assert res.ruta is None
    assert res.costo is None
    assert NOTA_SIN_RUTA in res.notas


# --- nombres de nodos ---


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_nombres_no_triviales(nombre):
    esp = espacio_grafo({"x0": ["x1"], "x1": ["x12"], "x12": []})
    res = _correr(nombre, esp, "x0", "x12")
    assert res.encontrada is True
    assert res.ruta == ["x0", "x1", "x12"]


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_nombres_numericos_con_enie_o_espacios_llegan_intactos(nombre):
    esp = espacio_grafo({"1": ["Ñandú"], "Ñandú": ["con espacio", "1"], "con espacio": []})
    res = _correr(nombre, esp, "1", "con espacio")
    assert res.encontrada is True
    # Los nombres salen tal cual en la ruta (un "1" no se vuelve el entero 1) y en la tabla.
    assert res.ruta == ["1", "Ñandú", "con espacio"]
    assert res.orden_expansion == ["1", "Ñandú", "con espacio"]
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Nodo extraído"].tolist() == ["1", "Ñandú", "con espacio"]
    texto = " ".join(str(celda) for celda in tabla.to_numpy().ravel())
    assert "Ñandú" in texto and "con espacio" in texto


# --- ciclos, nodos sin salida y propiedades ---


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_ciclos_y_nodos_sin_salida(nombre):
    adyacencia = {"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B", "D"], "D": []}
    res = _correr(nombre, espacio_grafo(adyacencia), "A", "D")
    assert res.encontrada is True
    aristas = {(origen, destino) for origen, vecinos in adyacencia.items() for destino in vecinos}
    assert res.ruta[0] == "A" and res.ruta[-1] == "D"
    assert _es_ruta_valida(res.ruta, aristas)
    assert res.costo == float(len(res.ruta) - 1)


def _grafo_dirigido_aleatorio(semilla: int) -> dict[str, list[str]]:
    """Grafo dirigido de 10 nodos, con más o menos aristas según la semilla."""
    azar = random.Random(semilla)
    nodos = [f"N{i}" for i in range(10)]
    probabilidad = azar.uniform(0.05, 0.3)
    return {
        origen: [destino for destino in nodos if destino != origen and azar.random() < probabilidad]
        for origen in nodos
    }


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_propiedad_ruta_valida_y_alcanzabilidad(nombre):
    for semilla in range(100):
        adyacencia = _grafo_dirigido_aleatorio(semilla)
        grafo = nx.DiGraph()
        grafo.add_nodes_from(adyacencia)
        grafo.add_edges_from(
            (origen, destino) for origen, vecinos in adyacencia.items() for destino in vecinos
        )
        extremos = random.Random(f"extremos-{semilla}")
        inicio, objetivo = extremos.choice(list(adyacencia)), extremos.choice(list(adyacencia))
        res = _correr(nombre, espacio_grafo(adyacencia), inicio, objetivo)
        donde = f"semilla {semilla}, de {inicio} a {objetivo}"
        assert res.encontrada == nx.has_path(grafo, inicio, objetivo), donde
        if res.encontrada:
            assert res.ruta[0] == inicio and res.ruta[-1] == objetivo, donde
            assert _es_ruta_valida(res.ruta, set(grafo.edges)), donde
            assert res.costo == float(len(res.ruta) - 1), donde
        else:
            assert res.ruta is None and res.costo is None, donde
            assert NOTA_SIN_RUTA in res.notas, donde


# --- inicio u objetivo que no son estados del problema ---

# Valores que no son estados de ningún espacio: no deben lanzar ni mostrarse mal.
VALORES_RAROS = [{"a": 1}, (1, 2, 3), "ab", None, 5, [0, 0]]


def _verifica_no_encontrada(res, malos: list[tuple[str, str]]) -> None:
    """``res`` no encontró nada y tiene una nota por cada ``(rol, texto)`` de ``malos``."""
    assert res.encontrada is False
    assert res.ruta is None
    assert res.costo is None
    assert res.orden_expansion == []
    assert res.pasos == []
    assert res.expansiones == 0
    assert res.generados == 0
    assert len(res.notas) == len(malos)
    for nota, (rol, texto) in zip(res.notas, malos):
        assert nota.startswith(f"El {rol} {texto} no es un estado del problema")


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_extremo_inexistente_en_grafo(nombre):
    esp = espacio_grafo({"A": ["B"], "B": []})
    _verifica_no_encontrada(_correr(nombre, esp, "Z", "B"), [("inicio", "Z")])
    _verifica_no_encontrada(_correr(nombre, esp, "A", "Z"), [("objetivo", "Z")])
    _verifica_no_encontrada(
        _correr(nombre, esp, "Y", "Z"), [("inicio", "Y"), ("objetivo", "Z")]
    )


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_extremo_pared_o_fuera_de_la_matriz_en_laberinto(nombre):
    esp = espacio_laberinto([[0, 1], [0, 0]])
    _verifica_no_encontrada(_correr(nombre, esp, (0, 1), (1, 1)), [("inicio", "(0, 1)")])
    _verifica_no_encontrada(_correr(nombre, esp, (0, 0), (0, 1)), [("objetivo", "(0, 1)")])
    _verifica_no_encontrada(_correr(nombre, esp, (0, 0), (5, 5)), [("objetivo", "(5, 5)")])
    _verifica_no_encontrada(_correr(nombre, esp, (-1, 0), (1, 1)), [("inicio", "(-1, 0)")])
    _verifica_no_encontrada(
        _correr(nombre, esp, (0, 1), (5, 5)), [("inicio", "(0, 1)"), ("objetivo", "(5, 5)")]
    )


@pytest.mark.parametrize("nombre", EN_GRAFO)
@pytest.mark.parametrize("raro", VALORES_RAROS, ids=repr)
def test_extremo_raro_en_grafo_no_lanza(nombre, raro):
    esp = espacio_grafo({"A": ["B"], "B": []})
    texto = raro if isinstance(raro, str) else repr(raro)
    _verifica_no_encontrada(_correr(nombre, esp, raro, "B"), [("inicio", texto)])
    _verifica_no_encontrada(_correr(nombre, esp, "A", raro), [("objetivo", texto)])


@pytest.mark.parametrize("nombre", EN_LABERINTO)
@pytest.mark.parametrize("raro", VALORES_RAROS, ids=repr)
def test_extremo_raro_en_laberinto_no_lanza(nombre, raro):
    esp = espacio_laberinto([[0, 0], [0, 0]])
    texto = raro if isinstance(raro, str) else repr(raro)
    _verifica_no_encontrada(_correr(nombre, esp, raro, (1, 1)), [("inicio", texto)])
    _verifica_no_encontrada(_correr(nombre, esp, (0, 0), raro), [("objetivo", texto)])


# --- tope de pasos registrados: el algoritmo corre completo, la tabla no crece sin límite ---

# Un grafo de 10 nodos con dos caminos de ida y vuelta: todo algoritmo expande más de 3.
GRAFO_DE_ROMBOS = {
    "A": ["B", "C"],
    "B": ["D", "E"],
    "C": ["F", "G"],
    "D": ["H"],
    "E": ["H"],
    "F": ["I"],
    "G": ["I"],
    "H": ["J"],
    "I": ["J"],
    "J": [],
}


def _verifica_recorte(nombre, espacio, inicio, objetivo, monkeypatch, tope=3) -> None:
    """Con ``tope`` pasos: mismo resultado, los primeros ``tope`` pasos y una sola nota."""
    completo = _correr(nombre, espacio, inicio, objetivo)
    assert completo.expansiones > tope  # el caso sí se recorta
    assert not any(nota.startswith(PREFIJO_TOPE_DE_PASOS) for nota in completo.notas)

    con_tope(monkeypatch, tope)
    recortado = _correr(nombre, espacio, inicio, objetivo)

    assert len(recortado.pasos) == tope
    assert recortado.pasos == completo.pasos[:tope]
    # El algoritmo corrió completo: lo único que cambia son los pasos y la nota del tope.
    notas_del_tope = [n for n in recortado.notas if n.startswith(PREFIJO_TOPE_DE_PASOS)]
    assert notas_del_tope == [nota_del_tope(tope, completo.expansiones)]
    notas_propias = [n for n in recortado.notas if n not in notas_del_tope]
    assert notas_propias == completo.notas
    assert (
        dataclasses.replace(recortado, pasos=completo.pasos, notas=completo.notas) == completo
    )
    assert recortado.expansiones == completo.expansiones


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_con_tope_el_grafo_da_el_mismo_resultado_y_solo_recorta_los_pasos(nombre, monkeypatch):
    _verifica_recorte(nombre, espacio_grafo(GRAFO_DE_ROMBOS), "A", "J", monkeypatch)


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_con_tope_el_grafo_de_ejemplo_da_el_mismo_resultado(nombre, monkeypatch):
    _verifica_recorte(nombre, espacio_de_ejemplo("grafo_costos.json"), "A", "H", monkeypatch, 2)


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_con_tope_el_laberinto_da_el_mismo_resultado_y_solo_recorta_los_pasos(
    nombre, monkeypatch
):
    espacio = espacio_laberinto([[0] * 5 for _ in range(5)])
    _verifica_recorte(nombre, espacio, (0, 0), (4, 4), monkeypatch, 4)


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_con_tope_la_ruta_y_el_costo_son_los_de_la_busqueda_sin_tope(nombre, monkeypatch):
    espacio = espacio_laberinto([[0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1]])
    completo = _correr(nombre, espacio, (0, 0), (2, 0))
    con_tope(monkeypatch, 2)
    recortado = _correr(nombre, espacio, (0, 0), (2, 0))
    assert recortado.encontrada is completo.encontrada is True
    assert recortado.ruta == completo.ruta
    assert recortado.costo == completo.costo
    assert recortado.orden_expansion == completo.orden_expansion
    assert recortado.generados == completo.generados


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_con_tope_sin_ruta_la_nota_del_tope_va_antes_de_la_de_ruta_inexistente(
    nombre, monkeypatch
):
    adyacencia = {**GRAFO_DE_ROMBOS, "J": [], "Z": []}
    espacio = espacio_grafo(adyacencia)
    completo = _correr(nombre, espacio, "A", "Z")
    assert completo.encontrada is False
    con_tope(monkeypatch, 3)
    recortado = _correr(nombre, espacio, "A", "Z")
    assert recortado.encontrada is False and recortado.ruta is None and recortado.costo is None
    assert recortado.notas[-1] == NOTA_SIN_RUTA
    assert recortado.notas[-2] == nota_del_tope(3, completo.expansiones)
    assert recortado.notas[:-2] == completo.notas[:-1]


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_con_tope_sin_registrar_no_hay_pasos_ni_nota(nombre, monkeypatch):
    espacio = espacio_laberinto([[0] * 5 for _ in range(5)])
    completo = _correr(nombre, espacio, (0, 0), (4, 4))
    con_tope(monkeypatch, 3)
    sin_pasos = _correr(nombre, espacio, (0, 0), (4, 4), registrar=False)
    assert sin_pasos.pasos == []
    assert sin_pasos.notas == completo.notas
    assert dataclasses.replace(completo, pasos=[]) == sin_pasos


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_justo_en_el_tope_no_se_recorta_nada_y_un_paso_menos_si(nombre, monkeypatch):
    espacio = espacio_laberinto([[0] * 4 for _ in range(4)])
    completo = _correr(nombre, espacio, (0, 0), (3, 3))
    n = completo.expansiones

    con_tope(monkeypatch, n)
    assert _correr(nombre, espacio, (0, 0), (3, 3)) == completo

    con_tope(monkeypatch, n - 1)
    uno_menos = _correr(nombre, espacio, (0, 0), (3, 3))
    assert len(uno_menos.pasos) == n - 1
    assert nota_del_tope(n - 1, n) in uno_menos.notas


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_con_tope_la_tabla_sigue_avisando_de_su_truncado(nombre, monkeypatch):
    espacio = espacio_laberinto([[0] * 5 for _ in range(5)])
    con_tope(monkeypatch, 4)
    res = _correr(nombre, espacio, (0, 0), (4, 4))
    tabla, truncada = pasos_a_dataframe(res, espacio, max_filas=3)
    assert len(tabla) == 3 and truncada is True
    tabla, truncada = pasos_a_dataframe(res, espacio, max_filas=4)
    assert len(tabla) == 4 and truncada is False


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_con_el_tope_real_un_espacio_chico_no_lleva_nota(nombre):
    espacio = espacio_laberinto([[0] * 6 for _ in range(6)])
    res = _correr(nombre, espacio, (0, 0), (5, 5))
    assert len(res.pasos) == res.expansiones <= MAX_PASOS_REGISTRADOS
    assert not any(nota.startswith(PREFIJO_TOPE_DE_PASOS) for nota in res.notas)


# --- un laberinto libre de 100 x 100: ni la memoria ni el tiempo se disparan ---

# Del rincón de arriba a la izquierda al de abajo a la derecha: BFS, DFS y UCS expanden
# bastante más que el tope (BFS y UCS casi las 10 000 celdas; DFS, unas 5 000). A* va casi directo
# (199 celdas): a igual f desempata por h.
LADO_GRANDE = 100
LIMITE_DE_MEMORIA = 250 * 1024 * 1024  # bytes de pico, medidos con tracemalloc
LIMITE_DE_TIEMPO_S = 10.0
CON_TOPE_EN_EL_LABERINTO_LIBRE = ("BFS", "DFS", "UCS")


def _laberinto_libre_grande():
    return espacio_laberinto([[0] * LADO_GRANDE for _ in range(LADO_GRANDE)])


def _fin() -> tuple[int, int]:
    return (LADO_GRANDE - 1, LADO_GRANDE - 1)


def _verifica_resultado_grande(nombre, res) -> None:
    assert res.encontrada is True
    assert res.ruta[0] == (0, 0) and res.ruta[-1] == _fin()
    assert res.costo >= 2 * (LADO_GRANDE - 1)  # la distancia Manhattan es la mínima
    assert len(res.pasos) == min(res.expansiones, MAX_PASOS_REGISTRADOS)
    if nombre in CON_TOPE_EN_EL_LABERINTO_LIBRE:
        assert res.expansiones > MAX_PASOS_REGISTRADOS
        assert len(res.pasos) == MAX_PASOS_REGISTRADOS == 2000
        assert sum(nota.startswith(PREFIJO_TOPE_DE_PASOS) for nota in res.notas) == 1
        assert nota_del_tope(MAX_PASOS_REGISTRADOS, res.expansiones) in res.notas


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_laberinto_libre_de_100_por_100_registrando_usa_poca_memoria(nombre):
    espacio = _laberinto_libre_grande()
    tracemalloc.start()
    try:
        res = _correr(nombre, espacio, (0, 0), _fin(), registrar=True)
        _actual, pico = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    _verifica_resultado_grande(nombre, res)
    assert pico <= LIMITE_DE_MEMORIA, f"{nombre}: pico de {pico / 1024 / 1024:.0f} MB"


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_laberinto_libre_de_100_por_100_registrando_tarda_poco(nombre):
    espacio = _laberinto_libre_grande()
    inicio = time.perf_counter()
    res = _correr(nombre, espacio, (0, 0), _fin(), registrar=True)
    duracion = time.perf_counter() - inicio
    _verifica_resultado_grande(nombre, res)
    assert duracion < LIMITE_DE_TIEMPO_S, f"{nombre}: {duracion:.1f} s"


def _comprobar_padres(res, inicio):
    """El padre de cada nodo expandido es un nodo ya expandido que lo tenía de vecino."""
    for paso in res.pasos:
        padre = paso.extra["padre"]
        if paso.actual == inicio and paso.iteracion == 0:
            assert padre is None
            continue
        previos = [p for p in res.pasos if p.iteracion < paso.iteracion and p.actual == padre]
        assert previos, f"el padre {padre!r} de {paso.actual!r} no se expandió antes"
        assert paso.actual in previos[0].vecinos


@pytest.mark.parametrize("nombre", EN_LABERINTO)
def test_el_padre_de_cada_paso_en_un_laberinto(nombre):
    esp = espacio_de_ejemplo("laberinto_notas.json")
    res = _correr(nombre, esp, (0, 0), (3, 3))
    _comprobar_padres(res, (0, 0))
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Padre"].iloc[0] == "—" and tabla["Padre"].iloc[1] == "(0, 0)"


@pytest.mark.parametrize("nombre", EN_GRAFO)
def test_el_padre_de_cada_paso_en_un_grafo(nombre):
    esp = espacio_de_ejemplo("grafo_costos.json")
    res = _correr(nombre, esp, "A", "H")
    _comprobar_padres(res, "A")
