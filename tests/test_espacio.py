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


# ---------------------------------------------------------------------------
# Laberinto con movimientos autorizados (4 u 8) y costo por movimiento (manual)
# ---------------------------------------------------------------------------

LIBRE_3X3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]


def _laberinto(matriz=LIBRE_3X3, **opciones):
    return crear_espacio(ProblemaLaberinto(matriz=matriz, **opciones))


def test_default_sigue_igual():
    problema = ProblemaLaberinto(matriz=LIBRE_3X3)
    assert (problema.movimientos, problema.costo_movimiento, problema.costo_diagonal) == (4, 1.0, None)
    esp = crear_espacio(problema)
    assert esp.vecinos((1, 1)) == [((0, 1), 1.0), ((2, 1), 1.0), ((1, 0), 1.0), ((1, 2), 1.0)]
    assert esp.ponderado is False
    assert esp.heuristica((0, 0), (2, 2)) == 4.0  # Manhattan
    # Las tablas de clase no cambian: el laberinto de clase sigue con 4 movimientos de costo 1.
    clase = cargar_ejemplo("laberinto_clase.json").problema
    assert (clase.movimientos, clase.costo_movimiento, clase.costo_diagonal) == (4, 1.0, None)


def test_orden_de_movimientos():
    esp = _laberinto(movimientos=8)
    # Arriba, abajo, izquierda, derecha y luego las diagonales: arriba-izq., arriba-der.,
    # abajo-izq., abajo-der.
    assert [v for v, _ in esp.vecinos((1, 1))] == [
        (0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (0, 2), (2, 0), (2, 2),
    ]
    # En una esquina solo quedan los movimientos que no se salen de la matriz.
    assert [v for v, _ in esp.vecinos((0, 0))] == [(1, 0), (0, 1), (1, 1)]


def test_ocho_movimientos_acorta_la_ruta():
    from integradora.busqueda.bfs import bfs
    from integradora.busqueda.ucs import ucs

    con_4 = ucs(_laberinto(), (0, 0), (2, 2))
    con_8 = ucs(_laberinto(movimientos=8), (0, 0), (2, 2))
    assert con_4.costo == 4.0 and len(con_4.ruta) == 5
    assert con_8.costo == 2.0 and con_8.ruta == [(0, 0), (1, 1), (2, 2)]
    assert bfs(_laberinto(movimientos=8), (0, 0), (2, 2)).ruta == con_8.ruta


def test_costo_por_movimiento_escala_el_costo():
    from integradora.busqueda.ucs import ucs

    esp = _laberinto(costo_movimiento=2.5)
    assert all(costo == 2.5 for _, costo in esp.vecinos((1, 1)))
    res = ucs(esp, (0, 0), (2, 2))
    assert res.costo == 2.5 * (len(res.ruta) - 1) == 10.0
    # Escalar todos los costos por igual no vuelve ponderado el laberinto (BFS sigue siendo óptimo).
    assert esp.ponderado is False


def test_costo_diagonal_propio():
    from integradora.busqueda.ucs import ucs

    barata = _laberinto(movimientos=8, costo_diagonal=1.5)
    assert dict(barata.vecinos((1, 1)))[(0, 0)] == 1.5
    assert dict(barata.vecinos((1, 1)))[(0, 1)] == 1.0
    assert ucs(barata, (0, 0), (2, 2)).costo == 3.0  # dos diagonales
    cara = _laberinto(movimientos=8, costo_diagonal=3.0)
    assert ucs(cara, (0, 0), (2, 2)).costo == 4.0  # conviene ir en horizontal y vertical
    # Con un costo distinto por tipo de movimiento ya no es uniforme.
    assert barata.ponderado is True
    # Sin costo_diagonal la diagonal cuesta lo mismo que un movimiento recto.
    asi = _laberinto(movimientos=8, costo_movimiento=2.0)
    assert dict(asi.vecinos((1, 1)))[(2, 2)] == 2.0 and asi.ponderado is False


def test_la_diagonal_puede_pasar_entre_dos_paredes():
    # No se exige "no cortar esquinas": decisión documentada del proyecto.
    esp = _laberinto([[0, 1], [1, 0]], movimientos=8)
    assert esp.vecinos((0, 0)) == [((1, 1), 1.0)]
    assert _laberinto([[0, 1], [1, 0]]).vecinos((0, 0)) == []  # con 4 movimientos queda aislada


def test_la_diagonal_no_entra_a_paredes_ni_sale_de_la_matriz():
    esp = _laberinto([[0, 0], [0, 1]], movimientos=8)
    assert [v for v, _ in esp.vecinos((0, 0))] == [(1, 0), (0, 1)]
    assert esp.vecinos((1, 1)) == []  # una pared no tiene vecinos


def test_heuristica_con_costo_minimo_y_distancia_del_movimiento():
    # 4 movimientos: costo mínimo × Manhattan; 8 movimientos: costo mínimo × Chebyshev.
    assert _laberinto(costo_movimiento=2.0).heuristica((0, 0), (2, 1)) == 6.0
    assert _laberinto(movimientos=8).heuristica((0, 0), (2, 1)) == 2.0
    # El costo mínimo permitido es el de la diagonal si es menor...
    assert _laberinto(movimientos=8, costo_movimiento=2.0, costo_diagonal=1.0).heuristica(
        (0, 0), (2, 1)
    ) == 2.0
    # ...y la diagonal no cuenta si solo hay 4 movimientos.
    assert _laberinto(costo_movimiento=2.0, costo_diagonal=0.5).heuristica((0, 0), (2, 1)) == 6.0
    assert _laberinto(costo_movimiento=0.0).heuristica((0, 0), (2, 1)) == 0.0
