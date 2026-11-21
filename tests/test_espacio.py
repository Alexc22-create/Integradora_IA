"""Pruebas de los espacios de búsqueda (grafo y laberinto)."""
import numpy as np
import pytest

from integradora.busqueda.espacio import crear_espacio
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import Heuristica, ProblemaGrafo, ProblemaLaberinto


def _espacio(ejemplo: str):
    return crear_espacio(cargar_ejemplo(ejemplo).problema)


def _grafo(adyacencia, heuristica=None):
    """Grafo mínimo armado a mano para casos que los ejemplos no cubren."""
    return ProblemaGrafo(
        adyacencia=adyacencia,
        dirigido=False,
        ponderado=False,
        tipo="grafo",
        heuristica=heuristica,
    )


def test_vecinos_grafo():
    esp = _espacio("grafo_lista.json")
    assert esp.vecinos("E") == [("B", 1.0), ("C", 1.0), ("G", 1.0), ("H", 1.0)]


def test_vecinos_grafo_con_costos_conserva_el_orden_del_json():
    esp = _espacio("grafo_costos.json")
    assert esp.vecinos("C") == [("A", 5.0), ("E", 1.0), ("F", 2.0)]


def test_vecinos_de_un_estado_desconocido_es_vacio():
    assert _espacio("grafo_lista.json").vecinos("Z") == []


def test_vecinos_laberinto():
    esp = _espacio("laberinto_notas.json")
    assert esp.vecinos((0, 0)) == [((0, 1), 1.0)]
    # Arriba, abajo, izquierda, derecha; las paredes se omiten.
    assert esp.vecinos((2, 1)) == [((1, 1), 1.0), ((2, 0), 1.0), ((2, 2), 1.0)]


def test_vecinos_laberinto_orden_arriba_abajo_izquierda_derecha():
    esp = crear_espacio(ProblemaLaberinto(matriz=[[0, 0, 0], [0, 0, 0], [0, 0, 0]]))
    assert [v for v, _ in esp.vecinos((1, 1))] == [(0, 1), (2, 1), (1, 0), (1, 2)]
    # En una esquina se omiten los movimientos que se salen de la matriz.
    assert [v for v, _ in esp.vecinos((2, 2))] == [(1, 2), (2, 1)]


def test_vecinos_laberinto_de_una_pared_o_fuera_de_la_matriz_es_vacio():
    esp = _espacio("laberinto_notas.json")
    assert esp.vecinos((0, 2)) == []  # pared
    assert esp.vecinos((9, 9)) == []  # fuera de la matriz
    assert esp.vecinos((-1, 0)) == []


def test_ponderado():
    assert _espacio("grafo_lista.json").ponderado is False
    assert _espacio("grafo_costos.json").ponderado is True
    # En un laberinto todos los movimientos cuestan 1.
    assert _espacio("laberinto_notas.json").ponderado is False


def test_heuristica_manhattan():
    esp = _espacio("laberinto_notas.json")
    assert len(esp.estados()) == 11  # el laberinto de la prueba es de 4×4
    assert esp.heuristica((0, 0), (3, 3)) == 6.0
    assert esp.tiene_heuristica((3, 3)) is True
    assert isinstance(esp.heuristica((0, 0), (3, 3)), float)
    assert esp.heuristica((3, 3), (3, 3)) == 0.0
    assert esp.heuristica((3, 0), (0, 3)) == 6.0


def test_heuristica_solo_para_su_objetivo():
    esp = _espacio("grafo_extendido.json")
    assert esp.heuristica("A", "H") == 8.0
    assert esp.heuristica("A", "G") is None
    assert esp.tiene_heuristica("H") is True
    assert esp.tiene_heuristica("G") is False
    assert _espacio("grafo_lista.json").tiene_heuristica("H") is False


def test_heuristica_sin_declarar_es_none():
    esp = _espacio("grafo_lista.json")
    assert esp.heuristica("A", "H") is None
    assert esp.tiene_heuristica("H") is False


def test_heuristica_con_nodo_sin_valor_es_none_pero_el_objetivo_cuenta():
    # tiene_heuristica solo mira el objetivo declarado, no que todos los nodos tengan valor.
    esp = crear_espacio(
        _grafo(
            {"A": {"B": 1.0}, "B": {"A": 1.0}},
            Heuristica(objetivo="B", valores={"B": 0}),
        )
    )
    assert esp.tiene_heuristica("B") is True
    assert esp.heuristica("B", "B") == 0.0
    assert esp.heuristica("A", "B") is None


def test_nombre_y_estados():
    esp = _espacio("grafo_lista.json")
    assert esp.nombre("A") == "A"
    assert esp.nombre((0, 1)) == "(0, 1)"
    assert esp.estados()[0] == "A"
    assert len(esp.estados()) == 8


def test_estados_del_grafo_siguen_el_orden_del_json():
    assert _espacio("grafo_lista.json").estados() == list("ABCDEFGH")


def test_estados_del_laberinto_son_las_celdas_libres_por_filas():
    esp = _espacio("laberinto_notas.json")
    assert esp.estados() == [
        (0, 0), (0, 1), (0, 3),
        (1, 1), (1, 3),
        (2, 0), (2, 1), (2, 2), (2, 3),
        (3, 0), (3, 3),
    ]


def test_nombre_de_celda_no_depende_del_tipo_de_entero():
    esp = _espacio("laberinto_notas.json")
    # Con NumPy 2 el repr de una tupla de np.int64 sería "(np.int64(0), np.int64(1))".
    assert esp.nombre((np.int64(0), np.int64(1))) == "(0, 1)"


def test_nombres_numericos_con_espacios_o_enie_quedan_intactos():
    adyacencia = {
        "1": {"Nodo ñ": 1.0, "a b": 1.0},
        "Nodo ñ": {"1": 1.0},
        "a b": {"1": 1.0},
    }
    esp = crear_espacio(_grafo(adyacencia))
    assert esp.estados() == ["1", "Nodo ñ", "a b"]
    assert [esp.nombre(e) for e in esp.estados()] == ["1", "Nodo ñ", "a b"]
    assert esp.vecinos("1") == [("Nodo ñ", 1.0), ("a b", 1.0)]


@pytest.mark.parametrize("invalido", [None, "A", {"A": ["B"]}, 42])
def test_crear_espacio_rechaza_otros_tipos(invalido):
    with pytest.raises(TypeError, match="grafo o un laberinto"):
        crear_espacio(invalido)


def test_crear_espacio_rechaza_un_problema_de_optimizacion():
    problema = cargar_ejemplo("optimizacion_funcion.json").problema
    with pytest.raises(TypeError, match="ProblemaOptimizacion"):
        crear_espacio(problema)
