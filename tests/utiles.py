"""Ayudas comunes de las pruebas de los algoritmos de búsqueda."""
from integradora.busqueda.espacio import EspacioBusqueda, crear_espacio
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import ProblemaGrafo, ProblemaLaberinto


def espacio_de_ejemplo(ejemplo: str) -> EspacioBusqueda:
    """Espacio de búsqueda del archivo ``ejemplos/<ejemplo>``."""
    return crear_espacio(cargar_ejemplo(ejemplo).problema)


def espacio_grafo(adyacencia: dict[str, list[str]]) -> EspacioBusqueda:
    """Espacio de un grafo dirigido sin costos ni heurística, a partir de listas de vecinos."""
    problema = ProblemaGrafo(
        adyacencia={
            nodo: {vecino: 1.0 for vecino in vecinos} for nodo, vecinos in adyacencia.items()
        },
        dirigido=True,
        ponderado=False,
        tipo="grafo",
    )
    return crear_espacio(problema)


def espacio_grafo_con_costos(adyacencia: dict[str, dict[str, float]]) -> EspacioBusqueda:
    """Espacio de un grafo dirigido con costos, a partir de ``{origen: {destino: costo}}``.

    No valida los costos: sirve también para construir a propósito costos negativos.
    """
    problema = ProblemaGrafo(
        adyacencia={
            origen: {destino: float(costo) for destino, costo in destinos.items()}
            for origen, destinos in adyacencia.items()
        },
        dirigido=True,
        ponderado=True,
        tipo="grafo",
    )
    return crear_espacio(problema)


def espacio_laberinto(matriz: list[list[int]]) -> EspacioBusqueda:
    """Espacio de un laberinto a partir de su matriz (0 libre, 1 pared)."""
    return crear_espacio(ProblemaLaberinto(matriz=matriz))
