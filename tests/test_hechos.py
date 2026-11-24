"""Pruebas de los hechos que el sistema experto saca del problema cargado."""
import copy

import pytest

from integradora.busqueda.espacio import crear_espacio
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import Heuristica
from integradora.experto.hechos import OPCIONES_META, analizar
from tests.utiles import adyacencia_aleatoria, con_limite, ejemplos_validos, objetivos_validos, problema_grafo

CLAVES = [
    "tipo",
    "dirigido",
    "ponderado",
    "costos_no_negativos",
    "heuristica_disponible",
    "heuristica_corresponde_al_objetivo",
    "heuristica_admisible",
    "n_nodos",
]
EJEMPLOS = ejemplos_validos()


def test_hechos_grafo_lista():
    assert analizar(cargar_ejemplo("grafo_lista.json").problema) == {
        "tipo": "grafo",
        "dirigido": False,
        "ponderado": False,
        "costos_no_negativos": True,
        "heuristica_disponible": False,
        "heuristica_corresponde_al_objetivo": None,
        "heuristica_admisible": None,
        "n_nodos": 8,
    }


def test_hechos_grafo_con_costos():
    hechos = analizar(cargar_ejemplo("grafo_costos.json").problema, "H")
    assert hechos["ponderado"] is True
    assert hechos["heuristica_disponible"] is False
    assert hechos["heuristica_corresponde_al_objetivo"] is None


def test_hechos_arbol():
    assert analizar(cargar_ejemplo("arbol_dirigido.json").problema, "x3") == {
        "tipo": "arbol",
        "dirigido": True,
        "ponderado": False,
        "costos_no_negativos": True,
        "heuristica_disponible": False,
        "heuristica_corresponde_al_objetivo": None,
        "heuristica_admisible": None,
        "n_nodos": 4,
    }


def test_hechos_de_un_arbol_con_heuristica():
    arbol = problema_grafo(
        {"R": {"S": 1, "T": 2}, "S": {"R": 1}, "T": {"R": 2}},
        dirigido=False,
        tipo="arbol",
        heuristica=Heuristica("T", {"R": 2.0, "S": 3.0, "T": 0.0}),
    )
    hechos = analizar(arbol, "T")
    assert hechos["tipo"] == "arbol"
    assert hechos["heuristica_disponible"] is True
    assert hechos["heuristica_corresponde_al_objetivo"] is True
    assert hechos["heuristica_admisible"] is True


def test_hechos_extendido():
    problema = cargar_ejemplo("grafo_extendido.json").problema

    hechos = analizar(problema, "H")
    assert hechos["heuristica_disponible"] is True
    assert hechos["heuristica_corresponde_al_objetivo"] is True
    assert hechos["heuristica_admisible"] is True

    # La heurística es hacia H: para otro objetivo no corresponde y no se verifica.
    hechos = analizar(problema, "G")
    assert hechos["heuristica_disponible"] is True
    assert hechos["heuristica_corresponde_al_objetivo"] is False
    assert hechos["heuristica_admisible"] is None

    # Sin objetivo no se sabe si corresponde.
    hechos = analizar(problema)
    assert hechos["heuristica_disponible"] is True
    assert hechos["heuristica_corresponde_al_objetivo"] is None
    assert hechos["heuristica_admisible"] is None


def test_hechos_con_heuristica_que_sobreestima():
    problema = cargar_ejemplo("grafo_extendido.json").problema
    problema.heuristica.valores["A"] = 10.0  # la distancia real de A a H es 9
    assert analizar(problema, "H")["heuristica_admisible"] is False


@pytest.mark.parametrize(
    "ejemplo, celdas_libres", [("laberinto_clase.json", 72), ("laberinto_notas.json", 11)]
)
def test_hechos_laberinto(ejemplo, celdas_libres):
    problema = cargar_ejemplo(ejemplo).problema
    hechos = analizar(problema, (0, 0))
    assert hechos == {
        "tipo": "laberinto",
        "dirigido": False,
        "ponderado": False,
        "costos_no_negativos": True,
        "heuristica_disponible": False,  # la distancia Manhattan la deriva la regla R03
        "heuristica_corresponde_al_objetivo": None,
        "heuristica_admisible": None,
        "n_nodos": celdas_libres,
    }
    assert hechos["n_nodos"] == len(crear_espacio(problema).estados())


def test_hechos_optimizacion():
    hechos = analizar(cargar_ejemplo("optimizacion_funcion.json").problema)
    assert hechos == {clave: None for clave in CLAVES} | {"tipo": "optimizacion"}
    assert hechos["n_nodos"] is None


def test_hechos_costos_negativos():
    problema = problema_grafo(
        {"A": {"B": 2, "G": 5}, "B": {"G": -1}, "G": {}},
        heuristica=Heuristica("G", {"A": 0.0, "B": 0.0, "G": 0.0}),
    )
    hechos = analizar(problema, "G")
    assert hechos["ponderado"] is True
    assert hechos["costos_no_negativos"] is False
    # Dijkstra no vale con costos negativos: la admisibilidad queda sin verificar.
    assert hechos["heuristica_corresponde_al_objetivo"] is True
    assert hechos["heuristica_admisible"] is None


def _objetivos_posibles(problema) -> list:
    """Sin objetivo, cada estado del problema y algo que no es un estado."""
    return [*objetivos_validos(problema), "no_es_un_nodo", (999, 999)]


@pytest.mark.parametrize("ejemplo", EJEMPLOS)
def test_hechos_de_todos_los_ejemplos_son_simples_y_no_fallan(ejemplo):
    problema = cargar_ejemplo(ejemplo).problema
    for objetivo in _objetivos_posibles(problema):
        hechos = analizar(problema, objetivo)
        assert list(hechos) == CLAVES, f"{ejemplo}, objetivo {objetivo}"
        for clave, valor in hechos.items():
            assert type(valor) in (bool, int, str, type(None)), f"{clave}={valor!r}"


def test_cada_llamada_da_un_diccionario_nuevo_y_no_toca_el_problema():
    problema = cargar_ejemplo("grafo_extendido.json").problema
    copia = copy.deepcopy(problema)
    primero = analizar(problema, "H")
    primero["tipo"] = "otro"
    primero["n_nodos"] = -1

    segundo = analizar(problema, "H")
    assert segundo["tipo"] == "grafo" and segundo["n_nodos"] == 8
    assert segundo is not primero
    assert problema == copia


def test_opciones_de_meta():
    busqueda = ["ruta_cualquiera", "menos_pasos", "menor_costo", "evaluar_heuristica"]
    assert OPCIONES_META == {
        "grafo": busqueda,
        "arbol": busqueda,
        "laberinto": busqueda,
        "optimizacion": ["optimizar"],
        "paisaje": ["optimizar"],
    }
    # Cada tipo tiene su propia lista: cambiar una no cambiaría las demás.
    assert len({id(opciones) for opciones in OPCIONES_META.values()}) == len(OPCIONES_META)


def test_analizar_un_grafo_grande_es_rapido():
    # El análisis se repite en cada recarga de la página: 2000 nodos y 20 000 aristas con
    # una heurística completa (todo en 0, admisible) no deben tardar ni un segundo.
    adyacencia = adyacencia_aleatoria(semilla=7, n_nodos=2000, n_aristas=20_000)
    problema = problema_grafo(
        adyacencia, heuristica=Heuristica("N0", {nodo: 0.0 for nodo in adyacencia})
    )
    with con_limite(1.0):
        hechos = analizar(problema, "N0")
    assert hechos["n_nodos"] == 2000
    assert hechos["heuristica_admisible"] is True


def test_hechos_laberinto_con_costo_distinto_en_la_diagonal_es_ponderado():
    problema = cargar_ejemplo("laberinto_8_movimientos.json").problema
    assert analizar(problema, (0, 0))["ponderado"] is True
    # Escalar todos los movimientos por igual no lo vuelve ponderado.
    problema.costo_diagonal = None
    problema.costo_movimiento = 2.0
    assert analizar(problema, (0, 0))["ponderado"] is False


def test_hechos_paisaje():
    # Como una optimización, un paisaje solo tiene tipo: no hay grafo, costos ni heurística.
    hechos = analizar(cargar_ejemplo("optimizacion_paisaje.json").problema)
    assert hechos == {clave: None for clave in CLAVES} | {"tipo": "paisaje"}
    assert OPCIONES_META["paisaje"] == ["optimizar"]


@pytest.mark.parametrize("tipo", ["grafo", "arbol", "laberinto"])
def test_los_problemas_de_busqueda_pueden_evaluar_una_heuristica(tipo):
    assert "evaluar_heuristica" in OPCIONES_META[tipo]
    assert "evaluar_heuristica" not in OPCIONES_META["optimizacion"]

