"""Búsqueda en amplitud (BFS) sobre cualquier ``EspacioBusqueda``.

Copia la lógica del notebook de clase ``semana_6_clase_1_bfs.py`` para que las
tablas coincidan con las de clase:

- cola FIFO;
- un nodo se marca como visitado al entrar a la cola (el inicio, desde el principio);
- los vecinos se recorren en el orden del espacio (el del JSON, o arriba, abajo,
  izquierda y derecha en un laberinto);
- el objetivo se prueba al extraerlo de la cola, y esa extracción cuenta como una
  expansión aunque el objetivo no se expanda.

BFS ignora los costos al buscar: minimiza el número de pasos, no el costo.
"""
from collections import deque

from integradora.busqueda.espacio import EspacioBusqueda, Estado
from integradora.busqueda.resultado import Paso, ResultadoBusqueda, costo_de_ruta

NOMBRE = "BFS"
NOTA_COSTOS = "BFS minimiza pasos, no costo"
NOTA_SIN_RUTA = "No existe ruta del inicio al objetivo"


def bfs(
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    registrar: bool = True,
) -> ResultadoBusqueda:
    """Busca la ruta con menos pasos de ``inicio`` a ``objetivo``.

    Con ``registrar=False`` no se guardan los ``pasos`` (para medir el tiempo del
    algoritmo sin el costo de armar la tabla). Un ``inicio`` u ``objetivo`` que no
    sea un estado del espacio (o que sea una pared) no lanza una excepción: la
    búsqueda no se encuentra y las ``notas`` dicen cuál es el problema.
    """
    notas = [NOTA_COSTOS] if espacio.ponderado else []

    problemas = _problemas_de_entrada(espacio, inicio, objetivo)
    if problemas:
        return ResultadoBusqueda(
            algoritmo=NOMBRE,
            encontrada=False,
            ruta=None,
            costo=None,
            orden_expansion=[],
            pasos=[],
            expansiones=0,
            generados=0,
            notas=notas + problemas,
        )

    # Agregamos el nodo inicial a la fila
    fila = deque([inicio])

    # De qué nodo llegamos a cada uno, para reconstruir la ruta. Sus llaves son los
    # nodos visitados, en el orden en que entraron a la fila.
    padre: dict[Estado, Estado | None] = {inicio: None}

    orden_expansion: list[Estado] = []
    pasos: list[Paso] = []
    generados = 1  # el inicio
    iteracion = 0
    encontrada = False

    while fila:
        frontera_antes = list(fila) if registrar else []

        # FIFO = First In, First Out
        actual = fila.popleft()
        orden_expansion.append(actual)

        vecinos: list[Estado] = []
        agregados: list[Estado] = []
        if actual != objetivo:
            vecinos = [vecino for vecino, _costo in espacio.vecinos(actual)]
            for vecino in vecinos:
                # Si el vecino no ha sido visitado: se marca y va al FINAL de la fila
                if vecino not in padre:
                    padre[vecino] = actual
                    fila.append(vecino)
                    agregados.append(vecino)
            generados += len(agregados)

        if registrar:
            pasos.append(
                Paso(
                    iteracion=iteracion,
                    actual=actual,
                    frontera_antes=frontera_antes,
                    vecinos=vecinos,
                    agregados=agregados,
                    frontera_despues=list(fila),
                    visitados=list(padre),
                )
            )

        # Como en el notebook, al llegar al objetivo se sale sin expandirlo.
        if actual == objetivo:
            encontrada = True
            break
        iteracion += 1

    if encontrada:
        ruta = _reconstruir_ruta(padre, objetivo)
        costo = costo_de_ruta(espacio, ruta)
    else:
        ruta, costo = None, None
        notas.append(NOTA_SIN_RUTA)

    return ResultadoBusqueda(
        algoritmo=NOMBRE,
        encontrada=encontrada,
        ruta=ruta,
        costo=costo,
        orden_expansion=orden_expansion,
        pasos=pasos,
        expansiones=len(orden_expansion),
        generados=generados,
        notas=notas,
    )


def _reconstruir_ruta(padre: dict[Estado, Estado | None], objetivo: Estado) -> list[Estado]:
    """Ruta del inicio al objetivo, siguiendo los padres desde el objetivo."""
    ruta: list[Estado] = []
    nodo: Estado | None = objetivo
    while nodo is not None:
        ruta.append(nodo)
        nodo = padre[nodo]
    ruta.reverse()
    return ruta


def _problemas_de_entrada(espacio: EspacioBusqueda, inicio: Estado, objetivo: Estado) -> list[str]:
    """Una nota por cada extremo que no es un estado del espacio."""
    estados = espacio.estados()
    return [
        f"El {rol} {_describir(espacio, estado)} no es un estado del problema "
        "(no existe o está bloqueado)."
        for rol, estado in (("inicio", inicio), ("objetivo", objetivo))
        if estado not in estados
    ]


def _describir(espacio: EspacioBusqueda, estado: object) -> str:
    """Texto de ``estado`` para un mensaje, sin fallar con un valor que no sea un estado."""
    try:
        return espacio.nombre(estado)
    except (TypeError, IndexError):
        return repr(estado)
