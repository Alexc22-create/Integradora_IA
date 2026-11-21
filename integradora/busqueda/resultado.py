"""Registro de los pasos y del resultado de una búsqueda, y su tabla de iteraciones.

Los algoritmos llenan ``Paso`` y ``ResultadoBusqueda`` con estados "en crudo";
``pasos_a_dataframe`` es el único lugar que los convierte en el texto de la
tabla que muestra la interfaz.

También viven aquí las piezas que comparten todos los algoritmos y que no
dependen de cómo recorre cada uno la frontera: el costo de una ruta, la
validación de inicio y objetivo, el resultado de una búsqueda que no llega a
empezar, la reconstrucción de la ruta a partir de los padres y el cierre del
resultado de una búsqueda que sí corrió (``resultado_final``).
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


# Columnas de BFS (y de DFS, que son las mismas: diseño §6.3); los demás algoritmos
# parten de estas y añaden las suyas.
_COLUMNAS_BASE = [
    "Iteración",
    "Frontera antes",
    "Nodo actual",
    "Vecinos",
    "Agregados",
    "Frontera después",
    "Visitados",
]

# Columnas de UCS (diseño §6.3).
_COLUMNAS_UCS = [
    "Iteración",
    "Frontera (g, nodo)",
    "Nodo actual",
    "g",
    "Vecinos con nuevo costo",
    "Mejoras",
    "Mejores costos",
]

# Columnas de la tabla de cada algoritmo, en orden. Cada tarea de algoritmo añade
# la suya. Un nombre que está en ``_CAMPOS_PASO`` se lee del campo del ``Paso``;
# cualquier otro nombre se lee de ``Paso.extra`` (con ese mismo nombre como clave, salvo
# que ``_CLAVES_DE_EXTRA`` le dé otra).
COLUMNAS_POR_ALGORITMO: dict[str, list[str]] = {
    "BFS": list(_COLUMNAS_BASE),
    "DFS": list(_COLUMNAS_BASE),
    "UCS": list(_COLUMNAS_UCS),
}

# Columna de la tabla -> campo de ``Paso`` del que se lee.
_CAMPOS_PASO = {
    "Iteración": "iteracion",
    "Frontera antes": "frontera_antes",
    "Frontera (g, nodo)": "frontera_antes",  # UCS: la cola de prioridad, como (g, nodo) ordenados
    "Nodo actual": "actual",
    "Vecinos": "vecinos",
    "Agregados": "agregados",
    "Frontera después": "frontera_despues",
    "Visitados": "visitados",
}

# Columna de la tabla -> clave de ``Paso.extra`` cuando no se llaman igual.
_CLAVES_DE_EXTRA = {
    "Mejores costos": "mejor_costo",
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


# Nota de todo algoritmo que agota la frontera sin llegar al objetivo.
NOTA_SIN_RUTA = "No existe ruta del inicio al objetivo"


def describir_estado(estado: object) -> str:
    """Texto de ``estado`` para un mensaje; no falla con ningún valor.

    Una cadena se muestra tal cual y cualquier otro valor con ``repr``: un dato que
    no es un estado (``None``, un diccionario, una tupla de tres números) se ve
    como lo que es, sin pasar por ``espacio.nombre``, que solo entiende estados.
    """
    return estado if isinstance(estado, str) else repr(estado)


def problemas_de_entrada(espacio: EspacioBusqueda, inicio: Estado, objetivo: Estado) -> list[str]:
    """Una nota por cada extremo (inicio u objetivo) que no es un estado del espacio.

    Un nodo que no existe, una pared del laberinto o una celda fuera de la matriz
    no son estados. Si ambos extremos son válidos devuelve una lista vacía.
    """
    estados = espacio.estados()
    return [
        f"El {rol} {describir_estado(estado)} no es un estado del problema "
        "(no existe o está bloqueado)."
        for rol, estado in (("inicio", inicio), ("objetivo", objetivo))
        if estado not in estados
    ]


def resultado_entrada_invalida(
    algoritmo: str, notas: list[str], problemas: list[str]
) -> ResultadoBusqueda:
    """Resultado de una búsqueda que no llega a empezar porque inicio u objetivo no valen.

    No se encuentra nada y no se expande ni se genera nada; ``notas`` (las propias
    del algoritmo) van antes que los ``problemas`` de ``problemas_de_entrada``.
    """
    return ResultadoBusqueda(
        algoritmo=algoritmo,
        encontrada=False,
        ruta=None,
        costo=None,
        orden_expansion=[],
        pasos=[],
        expansiones=0,
        generados=0,
        notas=notas + problemas,
    )


def reconstruir_ruta(padre: dict[Estado, Estado | None], objetivo: Estado) -> list[Estado]:
    """Ruta del inicio al objetivo, siguiendo los padres desde el objetivo.

    ``padre`` da, de cada nodo alcanzado, el nodo desde el que se llegó a él; el
    del inicio es ``None``.
    """
    ruta: list[Estado] = []
    nodo: Estado | None = objetivo
    while nodo is not None:
        ruta.append(nodo)
        nodo = padre[nodo]
    ruta.reverse()
    return ruta


def resultado_final(
    algoritmo: str,
    espacio: EspacioBusqueda,
    objetivo: Estado,
    *,
    encontrada: bool,
    padre: dict[Estado, Estado | None],
    orden_expansion: list[Estado],
    pasos: list[Paso],
    generados: int,
    notas: list[str],
    interrumpida: bool = False,
) -> ResultadoBusqueda:
    """Cierre común de una búsqueda que sí corrió: la ruta, su costo y el resultado.

    Si ``encontrada``, la ruta sale de seguir ``padre`` desde ``objetivo`` y su costo
    es el de sus aristas en ``espacio``. Si no, no hay ruta ni costo y se añade
    ``NOTA_SIN_RUTA`` al final de las notas, salvo que la búsqueda haya quedado
    ``interrumpida`` antes de agotar la frontera (UCS con un costo negativo): entonces
    no se sabe si existe ruta y la nota que explica el corte ya va en ``notas``. Las
    expansiones son las de ``orden_expansion``. No modifica ``notas`` ni comparte la
    lista con el resultado.
    """
    if encontrada:
        ruta = reconstruir_ruta(padre, objetivo)
        costo = costo_de_ruta(espacio, ruta)
        notas = list(notas)
    else:
        ruta, costo = None, None
        notas = list(notas) if interrumpida else notas + [NOTA_SIN_RUTA]

    return ResultadoBusqueda(
        algoritmo=algoritmo,
        encontrada=encontrada,
        ruta=ruta,
        costo=costo,
        orden_expansion=orden_expansion,
        pasos=pasos,
        expansiones=len(orden_expansion),
        generados=generados,
        notas=notas,
    )


def formatear_numero(valor: float) -> str:
    """Número como se muestra en tablas y notas: ``9.0`` -> ``9``, ``2.5`` -> ``2.5``.

    Es el único lugar que decide cómo se escribe un costo dentro de un texto.
    """
    return f"{valor:g}"


def _es_celda(valor: object) -> bool:
    """Un estado de laberinto: ``(fila, columna)`` con dos enteros."""
    return (
        isinstance(valor, tuple)
        and len(valor) == 2
        and all(isinstance(parte, int) for parte in valor)
    )


def _texto(valor: object, espacio: EspacioBusqueda) -> str:
    """Texto de un elemento: estados por su nombre, listas como ``[B, C]``.

    Los números decimales que van dentro de listas, tuplas y diccionarios se
    escriben con ``formatear_numero`` (``(2.0, B)`` -> ``(2, B)``) y un diccionario
    como ``A: 0, B: 2``, en el orden en que se insertó.
    """
    if isinstance(valor, list):
        return "[" + ", ".join(_texto(elemento, espacio) for elemento in valor) + "]"
    if _es_celda(valor):
        return espacio.nombre(valor)
    if isinstance(valor, tuple):  # p. ej. (g, nodo) en la frontera de UCS
        return "(" + ", ".join(_texto(elemento, espacio) for elemento in valor) + ")"
    if isinstance(valor, dict):  # p. ej. el mejor costo conocido de cada nodo en UCS
        return ", ".join(
            f"{_texto(clave, espacio)}: {_texto(elemento, espacio)}"
            for clave, elemento in valor.items()
        )
    if isinstance(valor, float):
        return formatear_numero(valor)
    return str(valor)


def _celda(valor: object, espacio: EspacioBusqueda) -> object:
    """Valor de una celda de la tabla: listas, tuplas y diccionarios pasan a texto.

    Un número suelto se deja igual, para que su columna siga siendo numérica.
    """
    if isinstance(valor, (list, tuple, dict)):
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
                valor = paso.extra.get(_CLAVES_DE_EXTRA.get(columna, columna))
            fila[columna] = _celda(valor, espacio)
        filas.append(fila)
    return pd.DataFrame(filas, columns=columnas), len(res.pasos) > max_filas
