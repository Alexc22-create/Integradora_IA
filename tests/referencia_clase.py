"""Referencias de clase: los algoritmos de los notebooks, convertidos en registros de filas.

``bfs_clase`` es la función ``bfs`` de ``semana_6_clase_1_bfs.py`` (Semana 6,
clase 1) con los ``print`` sustituidos por el registro de una fila por
iteración. La lógica no se toca, tampoco sus rarezas: el nodo se marca como
visitado al entrar a la fila, el objetivo se prueba al extraerlo y el notebook
sale en ese momento, sin expandirlo (por eso esa fila no tiene vecinos,
agregados ni fila después). Solo se omite lo que no entra en la tabla (el
orden de visita, el padre de cada nodo y la reconstrucción de la ruta).

Este módulo no importa el notebook ni la aplicación: así las pruebas comparan
la aplicación contra el código de clase y no contra sí misma.
"""
from collections import deque


def _texto(nodos) -> str:
    """Lista de nodos con el formato de la tabla de la aplicación: ``[B, C]``."""
    return "[" + ", ".join(nodos) + "]"


def bfs_clase(inicio: str, objetivo: str, grafo: dict[str, list[str]]) -> list[dict]:
    """Filas de la tabla de iteraciones del ``bfs`` de clase.

    Cada fila tiene las llaves ``Frontera antes``, ``Nodo actual``, ``Vecinos``,
    ``Agregados`` y ``Frontera después`` (los nodos con el formato ``[B, C]``).
    En la fila del objetivo solo están las dos primeras; las demás valen
    ``None`` porque el notebook no las imprime.
    """
    filas = []

    # Agregamos el nodo inicial a la fila
    fila = deque([inicio])

    # Guardamos los nodos en visitados
    visitados = {inicio}

    while len(fila) > 0:
        # "Fila antes de extraer"
        frontera_antes = _texto(fila)

        # FIFO = First In, First Out
        actual = fila.popleft()

        # Comprobar si llegamos a objetivo: el notebook sale sin expandirlo
        if actual == objetivo:
            filas.append(
                {
                    "Frontera antes": frontera_antes,
                    "Nodo actual": actual,
                    "Vecinos": None,
                    "Agregados": None,
                    "Frontera después": None,
                }
            )
            break

        # si no buscamos nuevos vecinos
        vecinos = grafo[actual]
        agregados = []

        # Analizar vecinos y descartar visitados
        for vecino in vecinos:
            # SI VECINO NO HA SIDO VISITADO
            if vecino not in visitados:
                # Marcarlo como visitado y agregarlo al FINAL de la cola
                visitados.add(vecino)
                fila.append(vecino)
                agregados.append(vecino)

        filas.append(
            {
                "Frontera antes": frontera_antes,
                "Nodo actual": actual,
                "Vecinos": _texto(vecinos),
                "Agregados": _texto(agregados),
                "Frontera después": _texto(fila),
            }
        )

    return filas
