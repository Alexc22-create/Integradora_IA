"""Casos límite que debe cumplir todo algoritmo de búsqueda registrado.

Las pruebas se parametrizan sobre ``ALGORITMOS``: registrar un algoritmo nuevo añade
sus casos sin tocar este archivo.

Los algoritmos que necesitan heurística (Greedy y A*) solo corren los casos de
laberinto, que siempre tiene distancia Manhattan. Los grafos de estas pruebas no
declaran una heurística, así que esos algoritmos no podrían ejecutarse sobre ellos.
"""
import dataclasses
import random

import networkx as nx
import pytest

from integradora.busqueda import ALGORITMOS, Algoritmo
from integradora.busqueda.bfs import bfs
from integradora.busqueda.resultado import NOTA_SIN_RUTA, pasos_a_dataframe
from tests.utiles import espacio_de_ejemplo, espacio_grafo, espacio_laberinto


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
    assert tabla["Nodo actual"].tolist() == ["1", "Ñandú", "con espacio"]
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
