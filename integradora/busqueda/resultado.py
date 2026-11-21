"""Registro de los pasos y del resultado de una búsqueda, y su tabla de iteraciones.

Los algoritmos llenan ``Paso`` y ``ResultadoBusqueda`` con estados "en crudo";
``pasos_a_dataframe`` es el único lugar que los convierte en el texto de la
tabla que muestra la interfaz.
"""
from dataclasses import dataclass, field

import pandas as pd

from integradora.busqueda.espacio import Estado, EspacioBusqueda


@dataclass
class Paso:
    """Una iteración de la búsqueda, tal como se muestra en la tabla.

    ``extra`` guarda los valores propios de cada algoritmo (g, h, f, ...), que
    las columnas de ``COLUMNAS_POR_ALGORITMO`` pueden nombrar por su clave.
    """

    iteracion: int
    actual: Estado
    frontera_antes: list
    vecinos: list
    agregados: list
    frontera_despues: list
    visitados: list
    extra: dict = field(default_factory=dict)


@dataclass
class ResultadoBusqueda:
    """Lo que devuelve un algoritmo de búsqueda."""

    algoritmo: str
    encontrada: bool
    ruta: list[Estado] | None
    costo: float | None
    orden_expansion: list[Estado]
    pasos: list[Paso]
    expansiones: int
    generados: int
    tiempo_s: float | None = None
    notas: list[str] = field(default_factory=list)


# Columnas de la tabla de cada algoritmo, en orden. Cada tarea de algoritmo añade
# la suya. Un nombre que está en ``_CAMPOS_PASO`` se lee del campo del ``Paso``;
# cualquier otro nombre se lee de ``Paso.extra`` con ese mismo nombre como clave.
COLUMNAS_POR_ALGORITMO: dict[str, list[str]] = {
    "BFS": [
        "Iteración",
        "Frontera antes",
        "Nodo actual",
        "Vecinos",
        "Agregados",
        "Frontera después",
        "Visitados",
    ],
}

# Columna de la tabla -> campo de ``Paso`` del que se lee.
_CAMPOS_PASO = {
    "Iteración": "iteracion",
    "Frontera antes": "frontera_antes",
    "Nodo actual": "actual",
    "Vecinos": "vecinos",
    "Agregados": "agregados",
    "Frontera después": "frontera_despues",
    "Visitados": "visitados",
}


def costo_de_ruta(espacio: EspacioBusqueda, ruta: list[Estado]) -> float:
    """Suma de los costos de las aristas de ``ruta``.

    Lanza ``ValueError`` si dos estados consecutivos no están unidos por una arista.
    """
    total = 0.0
    for origen, destino in zip(ruta, ruta[1:]):
        costo = next((c for vecino, c in espacio.vecinos(origen) if vecino == destino), None)
        if costo is None:
            raise ValueError(
                f"No hay una arista de {espacio.nombre(origen)} a {espacio.nombre(destino)}."
            )
        total += costo
    return total


def _es_celda(valor: object) -> bool:
    """Un estado de laberinto: ``(fila, columna)`` con dos enteros."""
    return (
        isinstance(valor, tuple)
        and len(valor) == 2
        and all(isinstance(parte, int) for parte in valor)
    )


def _texto(valor: object, espacio: EspacioBusqueda) -> str:
    """Texto de un elemento: estados por su nombre, listas como ``[B, C]``."""
    if isinstance(valor, list):
        return "[" + ", ".join(_texto(elemento, espacio) for elemento in valor) + "]"
    if _es_celda(valor):
        return espacio.nombre(valor)
    if isinstance(valor, tuple):  # p. ej. (g, nodo) en la frontera de UCS
        return "(" + ", ".join(_texto(elemento, espacio) for elemento in valor) + ")"
    return str(valor)


def _celda(valor: object, espacio: EspacioBusqueda) -> object:
    """Valor de una celda de la tabla: las listas y tuplas pasan a texto; el resto se deja igual."""
    if isinstance(valor, (list, tuple)):
        return _texto(valor, espacio)
    return valor


def pasos_a_dataframe(
    res: ResultadoBusqueda, espacio: EspacioBusqueda, max_filas: int = 500
) -> tuple[pd.DataFrame, bool]:
    """Tabla de iteraciones de ``res`` y si se recortó por superar ``max_filas``.

    Las columnas salen de ``COLUMNAS_POR_ALGORITMO[res.algoritmo]``. Si hay más
    de ``max_filas`` pasos se conservan los primeros ``max_filas`` y el segundo
    valor es ``True`` (la interfaz es quien avisa al usuario). Lanza
    ``ValueError`` si el algoritmo no tiene columnas registradas.
    """
    if max_filas < 0:
        raise ValueError("max_filas no puede ser negativo.")
    if res.algoritmo not in COLUMNAS_POR_ALGORITMO:
        raise ValueError(
            f'No hay columnas definidas para el algoritmo "{res.algoritmo}".'
        )
    columnas = COLUMNAS_POR_ALGORITMO[res.algoritmo]
    filas = []
    for paso in res.pasos[:max_filas]:
        fila = {}
        for columna in columnas:
            if columna in _CAMPOS_PASO:
                valor = getattr(paso, _CAMPOS_PASO[columna])
            else:
                valor = paso.extra.get(columna)
            fila[columna] = _celda(valor, espacio)
        filas.append(fila)
    return pd.DataFrame(filas, columns=columnas), len(res.pasos) > max_filas
