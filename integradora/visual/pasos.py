"""Estado de una búsqueda después de una iteración, para dibujarla paso a paso.

``situacion_del_paso`` toma el ``ResultadoBusqueda`` y el número de iteración que pide la
interfaz y devuelve qué nodo (o celda) se expande, cuáles están en la frontera y cuáles ya
se expandieron. Lo comparten ``dibujar_grafo`` y ``dibujar_laberinto``.

Nada aquí lanza una excepción por un dato raro: un ``paso`` que no es un entero, un
resultado sin pasos o una frontera con entradas que no se pueden usar como estado se
ignoran, y el dibujo vuelve a ser el del resultado completo.
"""
from typing import NamedTuple

from integradora.busqueda.resultado import Paso, ResultadoBusqueda

Estado = object


class Situacion(NamedTuple):
    """Qué se ve en la figura después de una iteración."""

    indice: int  # posición de la iteración en ``resultado.pasos``
    iteracion: object  # el número que muestra la tabla
    total: int  # cuántas iteraciones hay
    actual: Estado
    frontera: frozenset
    explorados: frozenset

    @property
    def es_la_ultima(self) -> bool:
        return self.indice == self.total - 1


def estado_de_frontera(entrada: object) -> Estado:
    """El estado de una entrada de la frontera.

    BFS y DFS guardan el estado solo; UCS, Greedy y A* guardan ``(prioridad, estado)``.
    En un laberinto el estado ya es una tupla ``(fila, columna)``, que no se confunde con
    una entrada con prioridad porque su último elemento es un número.
    """
    if isinstance(entrada, tuple) and len(entrada) >= 2 and isinstance(entrada[-1], (str, tuple)):
        return entrada[-1]
    return entrada


def _conjunto(estados: object) -> frozenset:
    """``frozenset`` de los estados que se pueden usar como clave; el resto se descarta."""
    resultado = set()
    for estado in estados if isinstance(estados, (list, tuple, set, frozenset)) else []:
        try:
            resultado.add(estado)
        except TypeError:
            continue
    return frozenset(resultado)


def situacion_del_paso(resultado: ResultadoBusqueda | None, paso: object) -> Situacion | None:
    """La situación después de la iteración ``paso``, o ``None`` si no hay nada que mostrar.

    Lo explorado son los nodos que ya se expandieron en iteraciones anteriores (no se usa
    ``Paso.visitados``: en BFS y DFS son los descubiertos, frontera incluida, y en UCS los
    cerrados). Así significa lo mismo en todos los algoritmos y coincide con ``visita=n``.

    ``paso`` fuera de rango se ajusta al primero o al último. Si ``paso`` no es un entero
    (un texto, un decimal, un booleano), si no hay resultado o si el resultado no guarda
    pasos, devuelve ``None``.
    """
    pasos = getattr(resultado, "pasos", None)
    if isinstance(paso, bool) or not isinstance(paso, int):
        return None
    if not isinstance(pasos, list) or not pasos or not all(isinstance(p, Paso) for p in pasos):
        return None
    indice = min(max(paso, 0), len(pasos) - 1)
    elegido = pasos[indice]
    frontera = _conjunto([estado_de_frontera(e) for e in elegido.frontera_despues or []])
    return Situacion(
        indice=indice,
        iteracion=elegido.iteracion,
        total=len(pasos),
        actual=elegido.actual,
        frontera=frontera,
        explorados=_conjunto([anterior.actual for anterior in pasos[:indice]]),
    )


def aviso_del_paso(situacion: Situacion, aviso: str | None = None) -> str:
    """Texto del título en el paso a paso: ``Iteración k de N`` y, si hay, el ``aviso``."""
    texto = f"Iteración {situacion.iteracion} de {situacion.total - 1}"
    return f"{texto} · {aviso}" if aviso else texto
