"""Espacios de búsqueda: la interfaz común que ven todos los algoritmos.

Un algoritmo de búsqueda no necesita saber si trabaja sobre un grafo o sobre un
laberinto: solo pide los vecinos de un estado, su heurística y su nombre para
mostrarlo. ``crear_espacio`` elige la implementación según el tipo de problema.

Los estados son el nombre del nodo (``str``) en un grafo y la celda
``(fila, columna)`` en un laberinto.
"""
from typing import Protocol

from integradora.datos.modelos import ProblemaGrafo, ProblemaLaberinto

Estado = str | tuple[int, int]

# Movimientos del laberinto, en el orden de clase: arriba, abajo, izquierda, derecha.
_MOVIMIENTOS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# Los de 8 movimientos añaden, tras los anteriores: arriba-izquierda, arriba-derecha,
# abajo-izquierda y abajo-derecha.
_DIAGONALES = ((-1, -1), (-1, 1), (1, -1), (1, 1))

# Valor de una celda libre en la matriz del laberinto (1 es una pared).
_LIBRE = 0


class EspacioBusqueda(Protocol):
    """Lo que un algoritmo de búsqueda necesita saber del problema."""

    ponderado: bool

    def vecinos(self, estado: Estado) -> list[tuple[Estado, float]]:
        """Vecinos de ``estado`` con el costo de llegar a cada uno, en orden fijo."""
        ...

    def heuristica(self, estado: Estado, objetivo: Estado) -> float | None:
        """Estimación h(n) de ``estado`` al ``objetivo``; ``None`` si no hay."""
        ...

    def tiene_heuristica(self, objetivo: Estado) -> bool:
        """Indica si hay una heurística utilizable para buscar hacia ``objetivo``."""
        ...

    def nombre(self, estado: Estado) -> str:
        """Texto con el que se muestra ``estado`` en las tablas."""
        ...

    def estados(self) -> list[Estado]:
        """Todos los estados del problema, en un orden estable."""
        ...


class EspacioGrafo:
    """Espacio de búsqueda sobre un grafo o árbol (lista de adyacencia)."""

    def __init__(self, problema: ProblemaGrafo) -> None:
        self._problema = problema
        self.ponderado: bool = problema.ponderado

    def vecinos(self, estado: Estado) -> list[tuple[Estado, float]]:
        """Vecinos en el orden del JSON; un estado que no es nodo no tiene vecinos."""
        destinos = self._problema.adyacencia.get(estado, {})
        return [(destino, float(costo)) for destino, costo in destinos.items()]

    def heuristica(self, estado: Estado, objetivo: Estado) -> float | None:
        """Valor declarado para ``estado``, solo si se declaró para ese ``objetivo``."""
        if not self.tiene_heuristica(objetivo):
            return None
        valor = self._problema.heuristica.valores.get(estado)
        return None if valor is None else float(valor)

    def tiene_heuristica(self, objetivo: Estado) -> bool:
        """Una heurística solo vale para el objetivo para el que se declaró."""
        declarada = self._problema.heuristica
        return declarada is not None and declarada.objetivo == objetivo

    def nombre(self, estado: Estado) -> str:
        """El nombre del nodo tal cual (sin transformarlo, aunque parezca un número)."""
        return estado if isinstance(estado, str) else _nombre_de_celda(estado)

    def estados(self) -> list[Estado]:
        """Nodos en el orden del JSON."""
        return list(self._problema.adyacencia)


class EspacioLaberinto:
    """Espacio de búsqueda sobre una matriz: 4 u 8 movimientos, cada uno con su costo.

    Con 8 movimientos una diagonal puede pasar entre dos paredes que se tocan por la
    esquina (no se exige "no cortar esquinas"); sí se exige que la celda de llegada sea libre.
    """

    def __init__(self, problema: ProblemaLaberinto) -> None:
        self._matriz = problema.matriz
        recto = problema.costo_movimiento
        diagonal = problema.costo_de_diagonal
        self._ocho = problema.movimientos == 8
        self._movimientos = [(d_fila, d_columna, recto) for d_fila, d_columna in _MOVIMIENTOS]
        if self._ocho:
            self._movimientos += [(d_fila, d_columna, diagonal) for d_fila, d_columna in _DIAGONALES]
        # El costo más bajo con el que se puede avanzar una celda: acota la heurística.
        self._costo_minimo = min(recto, diagonal) if self._ocho else recto
        # Solo es ponderado si no todos los movimientos cuestan lo mismo: escalar todos por
        # igual no cambia cuál es la ruta más corta (BFS sigue siendo óptimo).
        self.ponderado: bool = self._ocho and diagonal != recto

    def _es_libre(self, fila: int, columna: int) -> bool:
        """La celda está dentro de la matriz y no es una pared."""
        return (
            0 <= fila < len(self._matriz)
            and 0 <= columna < len(self._matriz[fila])
            and self._matriz[fila][columna] == _LIBRE
        )

    def vecinos(self, estado: Estado) -> list[tuple[Estado, float]]:
        """Celdas libres a un movimiento (arriba, abajo, izquierda, derecha y, con 8, las diagonales).

        Las paredes y las celdas fuera de la matriz se omiten. Una pared o una
        celda fuera de la matriz no tiene vecinos.
        """
        fila, columna = estado
        if not self._es_libre(fila, columna):
            return []
        return [
            ((fila + d_fila, columna + d_columna), costo)
            for d_fila, d_columna, costo in self._movimientos
            if self._es_libre(fila + d_fila, columna + d_columna)
        ]

    def heuristica(self, estado: Estado, objetivo: Estado) -> float | None:
        """Costo mínimo por movimiento × distancia en movimientos; nunca sobreestima.

        La distancia es la Manhattan con 4 movimientos y la Chebyshev con 8 (una diagonal
        avanza una fila y una columna a la vez). Cualquier ruta necesita al menos esos
        movimientos y cada uno cuesta al menos ``costo_minimo``.
        """
        d_fila = abs(estado[0] - objetivo[0])
        d_columna = abs(estado[1] - objetivo[1])
        pasos = max(d_fila, d_columna) if self._ocho else d_fila + d_columna
        return float(self._costo_minimo * pasos)

    def tiene_heuristica(self, objetivo: Estado) -> bool:
        """En un laberinto siempre hay distancia hacia cualquier celda."""
        return True

    def nombre(self, estado: Estado) -> str:
        """``(fila, columna)`` como texto."""
        return _nombre_de_celda(estado)

    def estados(self) -> list[Estado]:
        """Celdas libres, recorridas por filas."""
        return [
            (fila, columna)
            for fila, celdas in enumerate(self._matriz)
            for columna, valor in enumerate(celdas)
            if valor == _LIBRE
        ]


def _nombre_de_celda(celda: tuple[int, int]) -> str:
    """``(fila, columna)`` como texto; no usa ``str(tupla)`` para no depender del tipo de entero."""
    return f"({celda[0]}, {celda[1]})"


def crear_espacio(problema: ProblemaGrafo | ProblemaLaberinto) -> EspacioBusqueda:
    """Crea el espacio de búsqueda que corresponde al tipo de ``problema``."""
    if isinstance(problema, ProblemaGrafo):
        return EspacioGrafo(problema)
    if isinstance(problema, ProblemaLaberinto):
        return EspacioLaberinto(problema)
    raise TypeError(
        f"No se puede buscar sobre un problema de tipo {type(problema).__name__}: "
        "se esperaba un grafo o un laberinto."
    )
