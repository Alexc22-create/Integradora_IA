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
from integradora.busqueda.resultado import (
    Paso,
    RegistroDePasos,
    ResultadoBusqueda,
    problemas_de_entrada,
    resultado_entrada_invalida,
    resultado_final,
)

NOMBRE = "BFS"
NOTA_COSTOS = "BFS minimiza pasos, no costo"


def bfs(
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    registrar: bool = True,
) -> ResultadoBusqueda:
    """Busca la ruta con menos pasos de ``inicio`` a ``objetivo``.

    Con ``registrar=False`` no se guardan los ``pasos`` (para medir el tiempo del
    algoritmo sin el costo de armar la tabla). Con ``registrar=True`` se guardan los
    primeros ``MAX_PASOS_REGISTRADOS``: pasado ese tope el algoritmo sigue corriendo
    completo (ruta, costo y conteos no cambian) pero ya no arma más pasos, y una nota
    lo avisa. Un ``inicio`` u ``objetivo`` que no sea un estado del espacio (o que sea
    una pared) no lanza una excepción: la búsqueda no se encuentra y las ``notas``
    dicen cuál es el problema.
    """
    notas = [NOTA_COSTOS] if espacio.ponderado else []

    problemas = problemas_de_entrada(espacio, inicio, objetivo)
    if problemas:
        return resultado_entrada_invalida(NOMBRE, notas, problemas)

    # Agregamos el nodo inicial a la fila
    fila = deque([inicio])

    # De qué nodo llegamos a cada uno, para reconstruir la ruta. Sus llaves son los
    # nodos visitados, en el orden en que entraron a la fila.
    padre: dict[Estado, Estado | None] = {inicio: None}

    orden_expansion: list[Estado] = []
    registro = RegistroDePasos(registrar)
    generados = 1  # el inicio
    iteracion = 0
    encontrada = False

    while fila:
        # Solo se arma el paso (y sus copias de la fila y de los visitados) si cabe en el tope.
        registrando = registro.activo
        frontera_antes = list(fila) if registrando else []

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

        if registrando:
            registro.agregar(
                Paso(
                    iteracion=iteracion,
                    actual=actual,
                    frontera_antes=frontera_antes,
                    vecinos=vecinos,
                    agregados=agregados,
                    frontera_despues=list(fila),
                    visitados=list(padre),
                    extra={"padre": padre[actual]},
                )
            )
        else:
            registro.omitir()

        # Como en el notebook, al llegar al objetivo se sale sin expandirlo.
        if actual == objetivo:
            encontrada = True
            break
        iteracion += 1

    return resultado_final(
        NOMBRE,
        espacio,
        objetivo,
        encontrada=encontrada,
        padre=padre,
        orden_expansion=orden_expansion,
        registro=registro,
        generados=generados,
        notas=notas,
    )
