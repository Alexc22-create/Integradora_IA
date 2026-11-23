"""Distancias reales hacia un objetivo y verificación de que una heurística es admisible.

Una heurística h(n) es *admisible* si nunca sobreestima el costo real de llegar al
objetivo: h(n) <= d(n, objetivo) para todo nodo n. Con ella A* garantiza la ruta de menor
costo. Comprobarlo exige conocer d(n, objetivo) de cada nodo, y eso es un solo Dijkstra
desde el objetivo sobre las aristas invertidas (``distancias_hacia``).

Convenciones:

- las distancias son ``float`` y ``math.inf`` significa que el nodo no llega al objetivo;
- Dijkstra solo vale con costos >= 0: con una arista negativa (o un costo que no es un
  número) ``distancias_hacia`` lanza ``ValueError`` y ``es_admisible`` no puede verificar
  nada y devuelve ``None``;
- para saber qué h(n) hay que comparar se usa la misma regla que Greedy y A*
  (``HeuristicaConsultada``): un nodo sin h declarada vale infinito, salvo el propio
  objetivo, que vale 0. Así lo que aquí se declara admisible es lo que los algoritmos
  realmente usan;
- una h pasa si ``h(n) <= d(n) + _TOLERANCIA``: los costos decimales suman con error de
  redondeo (``0.7 + 0.1`` da ``0.7999999999999999``) y una h de ``0.8`` no sobreestima.
"""
import heapq
import math

from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import HeuristicaConsultada
from integradora.datos.modelos import ProblemaGrafo

# Cuánto puede pasarse h(n) de la distancia real por error de redondeo y seguir siendo admisible.
_TOLERANCIA = 1e-9


def _exigir_grafo(problema: object) -> None:
    """Lanza ``TypeError`` si ``problema`` no es un grafo o un árbol."""
    if not isinstance(problema, ProblemaGrafo):
        raise TypeError(
            f"Solo un grafo o un árbol tiene distancias hacia un objetivo: "
            f"se recibió un problema de tipo {type(problema).__name__}."
        )


def _es_nodo(problema: ProblemaGrafo, objetivo: object) -> bool:
    """``objetivo`` es el nombre de un nodo del problema (los nodos son siempre ``str``)."""
    return isinstance(objetivo, str) and objetivo in problema.adyacencia


def _costos_validos(problema: ProblemaGrafo) -> bool:
    """Todos los costos son números >= 0: la condición para que Dijkstra sea correcto."""
    if problema.tiene_costos_negativos:
        return False
    return not any(
        math.isnan(costo) for vecinos in problema.adyacencia.values() for costo in vecinos.values()
    )


def distancias_hacia(problema: ProblemaGrafo, objetivo: str) -> dict[str, float]:
    """Costo del camino más barato de cada nodo a ``objetivo``, según el sentido de las aristas.

    Es un Dijkstra desde ``objetivo`` sobre las aristas invertidas, así que sirve igual en
    un grafo dirigido, en uno no dirigido y en un árbol. El resultado tiene una entrada por
    cada nodo del problema (en el orden del JSON): ``0.0`` para el propio ``objetivo`` y
    ``math.inf`` para un nodo que no llega a él. Si ``objetivo`` no es un nodo, todos los
    nodos valen ``math.inf``. A igual distancia sale primero el nodo de menor nombre.

    Lanza ``ValueError`` si algún costo es negativo (o no es un número), porque Dijkstra
    no es correcto con ellos, y ``TypeError`` si ``problema`` no es un grafo.
    """
    _exigir_grafo(problema)
    if not _costos_validos(problema):
        raise ValueError(
            "No se pueden calcular las distancias con costos negativos (ni con costos que "
            "no son números): Dijkstra exige costos mayores o iguales que cero."
        )
    distancias = {nodo: math.inf for nodo in problema.adyacencia}
    if not _es_nodo(problema, objetivo):
        return distancias

    entrantes: dict[str, list[tuple[str, float]]] = {}
    for origen, vecinos in problema.adyacencia.items():
        for destino, costo in vecinos.items():
            entrantes.setdefault(destino, []).append((origen, costo))

    distancias[objetivo] = 0.0
    cola = [(0.0, objetivo)]
    while cola:
        distancia, nodo = heapq.heappop(cola)
        if distancia > distancias[nodo]:  # entrada vieja: ya se llegó a ``nodo`` por menos
            continue
        for origen, costo in entrantes.get(nodo, ()):
            nueva = distancia + costo
            if nueva < distancias[origen]:
                distancias[origen] = nueva
                heapq.heappush(cola, (nueva, origen))
    return distancias


def es_admisible(problema: ProblemaGrafo, objetivo: str) -> bool | None:
    """Indica si la heurística del problema es admisible hacia ``objetivo``.

    ``True`` si h(n) <= distancia real de n a ``objetivo`` para todo nodo que llega a él
    (uno que no llega no puede violarlo); ``False`` si algún nodo la sobreestima. Un nodo
    sin h declarada cuenta como infinito (y sobreestima si llega al objetivo), y el
    objetivo sin h declarada cuenta como 0, igual que en Greedy y A*.

    Devuelve ``None`` (no se puede decir) si el problema no tiene heurística, si está
    declarada para otro objetivo, si ``objetivo`` no es un nodo o si hay costos negativos
    (o que no son números); nunca lanza por ello. Lanza ``TypeError`` si ``problema`` no
    es un grafo: un laberinto no declara h, la deriva su espacio de búsqueda.
    """
    _exigir_grafo(problema)
    declarada = problema.heuristica
    if (
        declarada is None
        or declarada.objetivo != objetivo
        or not _es_nodo(problema, objetivo)
        or not _costos_validos(problema)
    ):
        return None

    h = HeuristicaConsultada(crear_espacio(problema), objetivo)
    # Con una distancia real infinita (el nodo no llega al objetivo) la comparación siempre
    # se cumple: ese nodo nunca viola la admisibilidad.
    return all(
        h(nodo) <= real + _TOLERANCIA for nodo, real in distancias_hacia(problema, objetivo).items()
    )
