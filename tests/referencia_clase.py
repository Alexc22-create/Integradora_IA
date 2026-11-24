"""Referencias de clase: los algoritmos de los notebooks, convertidos en registros de filas.

``bfs_clase`` es la función ``bfs`` de ``semana_6_clase_1_bfs.py`` (Semana 6,
clase 1) con los ``print`` sustituidos por el registro de una fila por
iteración. La lógica no se toca, tampoco sus rarezas: el nodo se marca como
visitado al entrar a la fila, el objetivo se prueba al extraerlo y el notebook
sale en ese momento, sin expandirlo (por eso esa fila no tiene vecinos,
agregados ni fila después). Solo se omite lo que no entra en la tabla (el
orden de visita, el padre de cada nodo y la reconstrucción de la ruta).

``dfs_clase`` hace lo mismo con la función ``dfs`` de ``semana_6_clase_2_dfs.py``
(Semana 6, clase 2), que sigue las mismas reglas con una pila LIFO en lugar de
una fila.

``ucs_clase`` es la función ``ucs`` de ``semana_6_clase_3_ucs.py`` (Semana 6,
clase 3): cola de prioridad con ``heapq`` de pares ``(costo, nodo)``, mejor
costo conocido de cada nodo y entradas obsoletas que se ignoran.

Este módulo no importa el notebook ni la aplicación: así las pruebas comparan
la aplicación contra el código de clase y no contra sí misma.
"""
import heapq
from collections import deque


def _texto(nodos) -> str:
    """Lista de nodos con el formato de la tabla de la aplicación: ``[B, C]``."""
    return "[" + ", ".join(nodos) + "]"


def bfs_clase(inicio: str, objetivo: str, grafo: dict[str, list[str]]) -> list[dict]:
    """Filas de la tabla de iteraciones del ``bfs`` de clase.

    Cada fila tiene las llaves ``Frontera antes``, ``Nodo extraído``, ``Vecinos``,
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
                    "Nodo extraído": actual,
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
                "Nodo extraído": actual,
                "Vecinos": _texto(vecinos),
                "Agregados": _texto(agregados),
                "Frontera después": _texto(fila),
            }
        )

    return filas


def dfs_clase(inicio: str, objetivo: str, grafo: dict[str, list[str]]) -> list[dict]:
    """Filas de la tabla de iteraciones del ``dfs`` de clase.

    Tiene las mismas llaves y el mismo formato que ``bfs_clase``; la frontera es
    la pila, de la base a la cima (``[C, B]``: sale primero ``B``). En la fila del
    objetivo solo están ``Frontera antes`` y ``Nodo extraído``; las demás valen
    ``None`` porque el notebook sale antes de imprimirlas.
    """
    filas = []

    # PILA LIFO guarda los nodos pendientes de explorar
    pila = [inicio]

    # VISITADOS: un nodo se marca como visitado cuando entra a la pila
    visitados = {inicio}

    while len(pila) > 0:
        # "Pila antes de extraer"
        frontera_antes = _texto(pila)

        # EXTRAER EL ÚLTIMO NODO: DFS usa pop() porque trabaja como pila LIFO
        actual = pila.pop()

        # COMPROBAR OBJETIVO: el notebook sale sin expandirlo
        if actual == objetivo:
            filas.append(
                {
                    "Frontera antes": frontera_antes,
                    "Nodo extraído": actual,
                    "Vecinos": None,
                    "Agregados": None,
                    "Frontera después": None,
                }
            )
            break

        # OBTENER VECINOS
        vecinos = grafo[actual]
        agregados = []

        # AGREGAR VECINOS A LA PILA
        # reversed(): [B, C] -> se agrega C y luego B, así B queda arriba y sale primero
        for vecino in reversed(vecinos):
            if vecino not in visitados:
                visitados.add(vecino)
                pila.append(vecino)
                agregados.append(vecino)

        filas.append(
            {
                "Frontera antes": frontera_antes,
                "Nodo extraído": actual,
                "Vecinos": _texto(vecinos),
                "Agregados": _texto(agregados),
                "Frontera después": _texto(pila),
            }
        )

    return filas


def ucs_clase(inicio: str, objetivo: str, grafo: dict[str, dict[str, int]]) -> list[dict]:
    """Filas de la tabla de iteraciones del ``ucs`` de clase.

    ``grafo`` es el del archivo JSON, ``{nodo: {vecino: costo}}`` (el notebook lo
    escribe como ``{nodo: [(vecino, costo), ...]}``; el orden de los vecinos es el
    mismo). Los costos son enteros, igual que en el notebook, así que se imprimen
    sin decimales sin formato especial.

    Una fila por cada iteración que de verdad procesa un nodo (las entradas
    obsoletas no son filas: el notebook las imprime y repite la misma iteración).
    Cada fila tiene las llaves:

    - ``Paso``, ``Frontera (g, nodo)`` (``sorted(frontera)`` antes de extraer,
      como ``[(0, A), (5, C)]``), ``Nodo extraído`` y ``g``;
    - ``Vecinos con nuevo costo`` (``A: 10, E: 6``: el costo hacia cada vecino),
      ``Mejoras`` (los vecinos descubiertos o mejorados: ``E: 9 → 6, F: 7``),
      ``Actualización de costos y padres`` (lo mismo con el padre, que el notebook no
      imprime: ``E: 9 → 6 (padre B → C), F: 7 (padre C)``), ``Padre`` (el del nodo
      extraído) y
      ``Mejores costos`` (``mejor_costo`` tras expandir: ``A: 0, B: 2``);
    - ``Ignoradas``: los ``Entrada ignorada: E con costo 9`` que el notebook imprimió
      justo antes de esta fila.

    En la fila del objetivo ``Vecinos con nuevo costo``, ``Mejoras`` y
    ``Mejores costos`` valen ``None`` porque el notebook sale antes de imprimirlos.
    Las entradas obsoletas que queden tras la última fila (frontera agotada sin
    llegar al objetivo) no se devuelven.
    """
    filas = []

    # Cola de prioridad: (costo_acumulado, nodo)
    frontera = [(0, inicio)]

    # Mejor costo conocido para cada nodo
    mejor_costo = {inicio: 0}
    padre = {inicio: None}  # no está en el notebook: lo pide la columna "Padre" del manual

    iteracion = 0
    ignoradas = []

    while len(frontera) > 0:
        # "Cola de prioridad antes de extraer"
        frontera_antes = (
            "[" + ", ".join(f"({costo}, {nodo})" for costo, nodo in sorted(frontera)) + "]"
        )

        # Extraer el nodo con MENOR costo acumulado
        costo_actual, actual = heapq.heappop(frontera)

        # Ignorar entradas antiguas que ya no representen el mejor costo conocido
        if costo_actual > mejor_costo[actual]:
            ignoradas.append(f"Entrada ignorada: {actual} con costo {costo_actual}")
            continue

        # Comprobar objetivo: el notebook sale sin expandirlo
        if actual == objetivo:
            filas.append(
                {
                    "Paso": iteracion,
                    "Frontera (g, nodo)": frontera_antes,
                    "Nodo extraído": actual,
                    "g": costo_actual,
                    "Vecinos con nuevo costo": None,
                    "Padre": padre[actual],
                    "Mejoras": None,
                    "Actualización de costos y padres": None,
                    "Mejores costos": None,
                    "Ignoradas": ignoradas,
                }
            )
            break

        nuevos_costos = []
        mejoras = []
        mejoras_con_padre = []
        for vecino, costo_arista in grafo[actual].items():
            nuevo_costo = costo_actual + costo_arista
            nuevos_costos.append(f"{vecino}: {nuevo_costo}")

            # Si es la primera vez que vemos el nodo o encontramos una ruta más barata
            if vecino not in mejor_costo or nuevo_costo < mejor_costo[vecino]:
                costo_anterior = mejor_costo.get(vecino, None)
                mejor_costo[vecino] = nuevo_costo
                heapq.heappush(frontera, (nuevo_costo, vecino))
                if costo_anterior is None:
                    mejoras.append(f"{vecino}: {nuevo_costo}")
                    mejoras_con_padre.append(f"{vecino}: {nuevo_costo} (padre {actual})")
                else:
                    mejoras.append(f"{vecino}: {costo_anterior} → {nuevo_costo}")
                    mejoras_con_padre.append(
                        f"{vecino}: {costo_anterior} → {nuevo_costo} "
                        f"(padre {padre[vecino]} → {actual})"
                    )
                padre[vecino] = actual

        filas.append(
            {
                "Paso": iteracion,
                "Frontera (g, nodo)": frontera_antes,
                "Nodo extraído": actual,
                "g": costo_actual,
                "Vecinos con nuevo costo": ", ".join(nuevos_costos),
                "Padre": padre[actual],
                "Mejoras": ", ".join(mejoras),
                "Actualización de costos y padres": ", ".join(mejoras_con_padre),
                "Mejores costos": ", ".join(
                    f"{nodo}: {costo}" for nodo, costo in mejor_costo.items()
                ),
                "Ignoradas": ignoradas,
            }
        )
        ignoradas = []
        iteracion += 1

    return filas
