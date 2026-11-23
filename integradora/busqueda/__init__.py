"""Algoritmos de búsqueda y su registro.

Todos comparten la firma ``funcion(espacio, inicio, objetivo, registrar=True)`` y
devuelven un ``ResultadoBusqueda``. ``ALGORITMOS`` es el único lugar donde la
interfaz y la comparativa los descubren: añadir un algoritmo es registrarlo aquí.

Los módulos de los algoritmos importan de ``espacio`` y ``resultado``, nunca de
este paquete, para no crear ciclos de importación.
"""
from dataclasses import dataclass
from typing import Callable

from integradora.busqueda.astar import a_estrella
from integradora.busqueda.bfs import bfs
from integradora.busqueda.dfs import dfs
from integradora.busqueda.greedy import greedy
from integradora.busqueda.resultado import ResultadoBusqueda
from integradora.busqueda.ucs import ucs


@dataclass(frozen=True)
class Algoritmo:
    """Un algoritmo de búsqueda registrado.

    ``requiere_heuristica`` indica si necesita h(n) (Greedy y A*) y, por tanto,
    solo se puede ejecutar si el espacio la tiene para el objetivo.
    ``requiere_costos_no_negativos`` indica si la interfaz deja de ofrecer el algoritmo en
    un grafo con aristas de costo negativo (UCS, Greedy y A*). UCS y A* solo son correctos
    sin ellas; Greedy no las exige (no usa los costos para buscar y termina igual), pero se
    excluye también por decisión de diseño (regla R06).
    """

    nombre: str
    funcion: Callable[..., ResultadoBusqueda]
    requiere_heuristica: bool
    requiere_costos_no_negativos: bool = False


ALGORITMOS: dict[str, Algoritmo] = {
    "BFS": Algoritmo("BFS", bfs, False),
    "DFS": Algoritmo("DFS", dfs, False),
    "UCS": Algoritmo("UCS", ucs, False, True),
    "Greedy": Algoritmo("Greedy", greedy, True, True),
    "A*": Algoritmo("A*", a_estrella, True, True),
}
