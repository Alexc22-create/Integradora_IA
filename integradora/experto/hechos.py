"""Hechos que el sistema experto saca del problema cargado (diseño §8.1).

``analizar`` devuelve siempre un diccionario con las mismas claves y en el mismo orden,
sea cual sea el tipo de problema, para que las reglas y la traza no tengan que preguntar
si un hecho existe:

- ``tipo``: ``"arbol"``, ``"grafo"``, ``"laberinto"``, ``"optimizacion"`` o ``"paisaje"``;
- ``dirigido``, ``ponderado``, ``costos_no_negativos``: del grafo o árbol; en un laberinto
  no es dirigido, no tiene costos negativos y solo es ponderado si la diagonal cuesta distinto
  del movimiento recto (escalar todos los movimientos por igual no lo es);
- ``heuristica_disponible``: el JSON trae h(n). Un laberinto vale ``False``: su distancia
  Manhattan no viene en el archivo, la deriva la regla R03;
- ``heuristica_corresponde_al_objetivo``: la h está declarada para el objetivo pedido;
- ``heuristica_admisible``: h nunca sobreestima la distancia real (se verifica con un
  Dijkstra inverso, ver ``heuristica.es_admisible``);
- ``n_nodos``: nodos del grafo o celdas libres del laberinto.

Un hecho que no aplica o que no se puede saber vale ``None``, nunca se omite: sin heurística
o sin objetivo no se sabe si corresponde; si no corresponde, o si hay costos negativos,
no se verifica la admisibilidad; una optimización o un paisaje solo tienen ``tipo``. Los valores son
``bool``, ``int``, ``str`` o ``None`` (sirven tal cual en una traza y en un JSON).
"""
from typing import Any

from integradora.busqueda.espacio import Estado, crear_espacio
from integradora.busqueda.heuristica import es_admisible
from integradora.datos.modelos import (
    Problema,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ProblemaPaisaje,
)

Hechos = dict[str, Any]

# Qué puede querer el usuario según el tipo de problema (diseño §8.1, la pregunta de la meta).
# Cada tipo tiene su propia lista, para que modificar una no afecte a las demás.
# ``evaluar_heuristica`` es la meta de quien quiere medir qué tan buena es la h(n): Greedy y A*.
OPCIONES_META: dict[str, list[str]] = {
    "grafo": ["ruta_cualquiera", "menos_pasos", "menor_costo", "evaluar_heuristica"],
    "arbol": ["ruta_cualquiera", "menos_pasos", "menor_costo", "evaluar_heuristica"],
    "laberinto": ["ruta_cualquiera", "menos_pasos", "menor_costo", "evaluar_heuristica"],
    "optimizacion": ["optimizar"],
    "paisaje": ["optimizar"],
}


def analizar(problema: Problema, objetivo: Estado | None = None) -> Hechos:
    """Hechos de ``problema`` y, si se da ``objetivo``, su relación con la heurística.

    Es barata (a lo sumo un Dijkstra) porque la interfaz la llama en cada recarga de la
    página. Con cualquier ``objetivo`` (``None``, un estado o algo que no lo es) y con
    cualquier problema que produzca el cargador, no lanza excepciones. Cada llamada
    devuelve un diccionario nuevo.
    """
    if isinstance(problema, ProblemaGrafo):
        return _hechos_de_grafo(problema, objetivo)
    if isinstance(problema, ProblemaLaberinto):
        espacio = crear_espacio(problema)
        return _hechos(
            "laberinto",
            dirigido=False,
            ponderado=espacio.ponderado,  # solo si recto y diagonal cuestan distinto
            costos_no_negativos=True,
            heuristica_disponible=False,
            n_nodos=len(espacio.estados()),
        )
    if isinstance(problema, ProblemaOptimizacion):
        return _hechos("optimizacion")
    if isinstance(problema, ProblemaPaisaje):
        return _hechos("paisaje")
    raise TypeError(
        f"No se pueden analizar los hechos de {type(problema).__name__}: "
        "se esperaba un grafo, un laberinto, un problema de optimización o un paisaje."
    )


def _hechos_de_grafo(problema: ProblemaGrafo, objetivo: Estado | None) -> Hechos:
    """Hechos de un grafo o árbol; la heurística se compara con ``objetivo`` si se da."""
    declarada = problema.heuristica
    corresponde = None
    admisible = None
    if declarada is not None and objetivo is not None:
        corresponde = bool(declarada.objetivo == objetivo)
        if corresponde:
            admisible = es_admisible(problema, objetivo)
    return _hechos(
        problema.tipo,
        dirigido=problema.dirigido,
        ponderado=problema.ponderado,
        costos_no_negativos=not problema.tiene_costos_negativos,
        heuristica_disponible=declarada is not None,
        heuristica_corresponde_al_objetivo=corresponde,
        heuristica_admisible=admisible,
        n_nodos=len(problema.adyacencia),
    )


def _hechos(
    tipo: str,
    *,
    dirigido: bool | None = None,
    ponderado: bool | None = None,
    costos_no_negativos: bool | None = None,
    heuristica_disponible: bool | None = None,
    heuristica_corresponde_al_objetivo: bool | None = None,
    heuristica_admisible: bool | None = None,
    n_nodos: int | None = None,
) -> Hechos:
    """Los hechos con todas sus claves y en su orden; lo que no se da vale ``None``.

    Es el único lugar que define cuáles son los hechos y en qué orden van.
    """
    return {
        "tipo": tipo,
        "dirigido": dirigido,
        "ponderado": ponderado,
        "costos_no_negativos": costos_no_negativos,
        "heuristica_disponible": heuristica_disponible,
        "heuristica_corresponde_al_objetivo": heuristica_corresponde_al_objetivo,
        "heuristica_admisible": heuristica_admisible,
        "n_nodos": n_nodos,
    }
