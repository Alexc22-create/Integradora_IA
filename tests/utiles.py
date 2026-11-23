"""Ayudas comunes de las pruebas de los algoritmos de búsqueda."""
import signal
from contextlib import contextmanager

from integradora.busqueda.espacio import EspacioBusqueda, crear_espacio
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import Heuristica, ProblemaGrafo, ProblemaLaberinto

# Texto de las notas de Greedy y A* sobre la h de los nodos que no la declaran.
PREFIJO_SIN_H = "Sin h declarada (se trata como infinita): "


def nota_objetivo_sin_h(objetivo: str) -> str:
    """La nota de un objetivo sin h declarada: su h se toma como 0, no como infinita."""
    return f"El objetivo {objetivo} no tiene h declarada: se toma h = 0"


def con_tope(monkeypatch, tope: int) -> None:
    """Pone en ``tope`` el máximo de pasos registrados (los algoritmos lo leen al usarlo)."""
    monkeypatch.setattr("integradora.busqueda.resultado.MAX_PASOS_REGISTRADOS", tope)


def nota_del_tope(tope: int, expansiones: int) -> str:
    """La nota que avisa de que solo se registraron ``tope`` pasos de ``expansiones``."""
    return (
        f"Solo se registraron los primeros {tope} pasos de {expansiones}; "
        "el algoritmo corrió completo."
    )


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


def espacio_grafo_con_heuristica(
    adyacencia: dict[str, list[str] | dict[str, float]],
    objetivo: str,
    valores: dict[str, float],
    *,
    dirigido: bool = True,
) -> EspacioBusqueda:
    """Espacio de un grafo con la heurística ``valores`` hacia ``objetivo``.

    ``adyacencia`` da, por nodo, un diccionario ``{destino: costo}`` o una lista de
    destinos (costo 1). ``valores`` puede omitir nodos: un nodo sin valor no tiene h
    declarada. No valida nada: sirve también para construir a propósito costos negativos.
    Con ``dirigido=False`` solo cambia la bandera del problema; el espacio usa la
    adyacencia tal cual, así que las aristas de ida y vuelta hay que darlas completas.
    """
    problema = ProblemaGrafo(
        adyacencia={origen: _con_costos(destinos) for origen, destinos in adyacencia.items()},
        dirigido=dirigido,
        ponderado=True,
        tipo="grafo",
        heuristica=Heuristica(
            objetivo=objetivo, valores={nodo: float(valor) for nodo, valor in valores.items()}
        ),
    )
    return crear_espacio(problema)


def _con_costos(destinos: list[str] | dict[str, float]) -> dict[str, float]:
    """``{destino: costo}`` a partir de ese mismo diccionario o de una lista (costo 1)."""
    if isinstance(destinos, dict):
        return {destino: float(costo) for destino, costo in destinos.items()}
    return {destino: 1.0 for destino in destinos}


@contextmanager
def con_limite(segundos: float):
    """Falla si el bloque tarda más de ``segundos`` (un algoritmo colgado no detiene la suite).

    Usa una señal POSIX; donde no existe (Windows) no pone límite y el bloque corre igual.
    """
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _agotado(numero, marco):
        raise TimeoutError(f"el bloque tardó más de {segundos} s: ¿se colgó?")

    anterior = signal.signal(signal.SIGALRM, _agotado)
    signal.setitimer(signal.ITIMER_REAL, segundos)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, anterior)
