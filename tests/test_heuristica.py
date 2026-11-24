"""Pruebas de las distancias reales hacia un objetivo y de la verificación de admisibilidad."""
import math
import random

import networkx as nx
import pytest

from integradora.busqueda.heuristica import distancias_hacia, es_admisible
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import Heuristica, ProblemaLaberinto
from tests.utiles import adyacencia_aleatoria, problema_grafo

INF = math.inf


def test_distancias_hacia():
    problema = cargar_ejemplo("grafo_costos.json").problema
    # A llega a H por C y F (5 + 2 + 2); H está a distancia cero de sí mismo.
    assert distancias_hacia(problema, "H") == {
        "A": 9.0, "B": 11.0, "C": 4.0, "D": 10.0, "E": 5.0, "F": 2.0, "G": 7.0, "H": 0.0,
    }


def test_distancias_hacia_respeta_el_sentido_de_las_aristas():
    # Ir hacia C no es lo mismo que salir de C: A -> B -> C cuesta 2, pero C -> A cuesta 10.
    # D solo se alcanza desde C y E solo entra a A: D no llega a C; E sí, pasando por A.
    problema = problema_grafo({
        "A": {"B": 1}, "B": {"C": 1}, "C": {"A": 10, "D": 3}, "D": {}, "E": {"A": 1},
    })
    assert distancias_hacia(problema, "C") == {"A": 2.0, "B": 1.0, "C": 0.0, "D": INF, "E": 3.0}


def test_distancias_hacia_con_aristas_de_costo_cero():
    sin_ciclo = problema_grafo({"A": {"B": 0}, "B": {"C": 0}, "C": {}})
    assert distancias_hacia(sin_ciclo, "C") == {"A": 0.0, "B": 0.0, "C": 0.0}
    # Un ciclo de costo cero no hace dar vueltas: 0 + 0 no mejora la distancia conocida.
    con_ciclo = problema_grafo({"A": {"B": 0}, "B": {"A": 0, "C": 0}, "C": {}})
    assert distancias_hacia(con_ciclo, "C") == {"A": 0.0, "B": 0.0, "C": 0.0}


def test_distancias_hacia_un_objetivo_que_no_es_nodo():
    problema = problema_grafo({"A": {"B": 1}, "B": {"A": 1}})
    assert distancias_hacia(problema, "Z") == {"A": INF, "B": INF}


@pytest.mark.parametrize("costo", [-1.0, -INF, math.nan], ids=["negativo", "-inf", "nan"])
def test_distancias_hacia_rechaza_costos_que_dijkstra_no_admite(costo):
    problema = problema_grafo({"A": {"B": 1}, "B": {"G": costo}, "G": {}})
    with pytest.raises(ValueError, match="costos negativos"):
        distancias_hacia(problema, "G")


@pytest.mark.parametrize("dirigido", [True, False], ids=["dirigido", "no_dirigido"])
def test_distancias_hacia_igual_a_networkx(dirigido):
    for semilla in range(100):
        azar = random.Random(semilla)
        n_nodos = azar.randint(2, 12)
        maximo = n_nodos * (n_nodos - 1) // (1 if dirigido else 2)
        n_aristas = azar.randint(1, min(maximo, 3 * n_nodos))
        adyacencia = adyacencia_aleatoria(semilla, n_nodos, n_aristas, dirigido=dirigido)
        grafo = nx.DiGraph() if dirigido else nx.Graph()
        grafo.add_nodes_from(adyacencia)
        for origen, destinos in adyacencia.items():
            for destino, costo in destinos.items():
                grafo.add_edge(origen, destino, weight=costo)
        objetivo = azar.choice(list(adyacencia))

        obtenidas = distancias_hacia(problema_grafo(adyacencia, dirigido=dirigido), objetivo)

        esperadas = {nodo: _distancia_networkx(grafo, nodo, objetivo) for nodo in adyacencia}
        assert obtenidas == esperadas, f"semilla {semilla}, hacia {objetivo}"


def _distancia_networkx(grafo: nx.Graph, origen: str, objetivo: str) -> float:
    """Costo del camino más barato de ``origen`` a ``objetivo``; infinito si no hay camino."""
    try:
        return float(nx.dijkstra_path_length(grafo, origen, objetivo, weight="weight"))
    except nx.NetworkXNoPath:
        return INF


def test_es_admisible():
    extendido = cargar_ejemplo("grafo_extendido.json").problema
    assert es_admisible(extendido, "H") is True

    extendido.heuristica.valores["A"] = 10.0  # la distancia real de A a H es 9
    assert es_admisible(extendido, "H") is False

    # La heurística está declarada hacia H: hacia G no se puede decir nada.
    assert es_admisible(extendido, "G") is None
    sin_heuristica = cargar_ejemplo("grafo_costos.json").problema
    assert es_admisible(sin_heuristica, "H") is None


# Un camino A -> B -> G de costo 2, y X, al que se llega desde G pero que no llega a G.
_CAMINO = {"A": {"B": 1}, "B": {"G": 1}, "G": {"X": 1}, "X": {}}


@pytest.mark.parametrize(
    "valores, esperado",
    [
        ({"A": 2, "B": 1, "G": 0}, True),  # X no llega a G: que no tenga h no importa
        ({"A": 2, "B": 1}, True),  # la meta sin h declarada vale 0
        ({"A": 2, "G": 0}, False),  # B llega a G y sin h valdría infinito: sobreestima
    ],
    ids=["inalcanzable_sin_h", "meta_sin_h", "nodo_con_camino_sin_h"],
)
def test_es_admisible_con_heuristica_parcial(valores, esperado):
    problema = problema_grafo(_CAMINO, heuristica=Heuristica("G", valores))
    assert es_admisible(problema, "G") is esperado


def test_es_admisible_tolera_el_redondeo_de_los_decimales():
    # En coma flotante 0.7 + 0.1 da 0.7999999999999999: una h de 0.8 no sobreestima.
    problema = problema_grafo(
        {"A": {"B": 0.1}, "B": {"G": 0.7}, "G": {}},
        heuristica=Heuristica("G", {"A": 0.8, "B": 0.7, "G": 0.0}),
    )
    assert es_admisible(problema, "G") is True
    problema.heuristica.valores["A"] = 0.8 + 1e-6  # un exceso real sí cuenta
    assert es_admisible(problema, "G") is False


def test_es_admisible_sin_resultado_cuando_no_se_puede_verificar():
    # El objetivo declarado no es un nodo.
    no_es_nodo = problema_grafo(
        {"A": {"B": 1}, "B": {}}, heuristica=Heuristica("Z", {"A": 1.0, "Z": 0.0})
    )
    assert es_admisible(no_es_nodo, "Z") is None
    # Con un costo negativo o que no es un número Dijkstra no vale; no se lanza nada.
    for costo in (-1.0, math.nan):
        con_costo_invalido = problema_grafo(
            {"A": {"G": costo}, "G": {}}, heuristica=Heuristica("G", {"A": 0.0, "G": 0.0})
        )
        assert es_admisible(con_costo_invalido, "G") is None


@pytest.mark.parametrize("funcion", [distancias_hacia, es_admisible])
def test_solo_aceptan_grafos(funcion):
    with pytest.raises(TypeError, match="grafo"):
        funcion(ProblemaLaberinto(matriz=[[0, 0]]), "A")


# --- laberinto con 8 movimientos: la heurística hacia el objetivo nunca sobreestima ---


def _laberinto_aleatorio(semilla: int) -> ProblemaLaberinto:
    azar = random.Random(semilla)
    filas, columnas = azar.randint(2, 6), azar.randint(2, 6)
    matriz = [[int(azar.random() < 0.3) for _ in range(columnas)] for _ in range(filas)]
    return ProblemaLaberinto(
        matriz=matriz,
        movimientos=azar.choice([4, 8]),
        costo_movimiento=azar.choice([0.0, 1.0, 2.5]),
        costo_diagonal=azar.choice([None, 0.0, 1.0, 1.4, 3.0]),
    )


def test_heuristica_chebyshev_admisible():
    from integradora.busqueda.espacio import crear_espacio
    from integradora.busqueda.ucs import ucs

    revisados = ocho = 0
    for semilla in range(150):
        problema = _laberinto_aleatorio(semilla)
        esp = crear_espacio(problema)
        celdas = esp.estados()
        for inicio in celdas:
            for objetivo in celdas:
                real = ucs(esp, inicio, objetivo).costo
                if real is None:
                    continue  # sin ruta: nada que sobreestimar
                assert esp.heuristica(inicio, objetivo) <= real + 1e-9, (
                    f"semilla {semilla}: {inicio} -> {objetivo}"
                )
                revisados += 1
                ocho += problema.movimientos == 8
    assert revisados > 1000 and ocho > 300  # la propiedad se ejerció con ambos tipos
