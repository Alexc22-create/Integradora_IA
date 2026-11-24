"""Búsqueda en profundidad (DFS) sobre cualquier ``EspacioBusqueda``.

Copia la lógica del notebook de clase ``semana_6_clase_2_dfs.py`` para que las
tablas coincidan con las de clase:

- pila LIFO: se extrae el último nodo agregado;
- un nodo se marca como visitado al entrar a la pila (el inicio, desde el principio);
- los vecinos se agregan con ``reversed()``, de modo que el primero de la lista
  queda arriba y sale primero (el orden del espacio: el del JSON, o arriba, abajo,
  izquierda y derecha en un laberinto). No es exactamente el orden de un DFS
  recursivo; se mantiene porque es el de clase;
- el objetivo se prueba al extraerlo de la pila, y esa extracción cuenta como una
  expansión aunque el objetivo no se expanda.

DFS ignora los costos al buscar y no garantiza la ruta más corta ni la más barata.
"""
from integradora.busqueda.espacio import EspacioBusqueda, Estado
from integradora.busqueda.resultado import (
    Paso,
    RegistroDePasos,
    ResultadoBusqueda,
    problemas_de_entrada,
    resultado_entrada_invalida,
    resultado_final,
)

NOMBRE = "DFS"
NOTA_COSTOS = "DFS no minimiza costo"


def dfs(
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    registrar: bool = True,
) -> ResultadoBusqueda:
    """Busca una ruta de ``inicio`` a ``objetivo`` yendo siempre a lo más profundo.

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

    # PILA LIFO: guarda los nodos pendientes de explorar (la cima es el último)
    pila = [inicio]

    # De qué nodo llegamos a cada uno, para reconstruir la ruta. Sus llaves son los
    # nodos visitados, en el orden en que entraron a la pila.
    padre: dict[Estado, Estado | None] = {inicio: None}

    orden_expansion: list[Estado] = []
    registro = RegistroDePasos(registrar)
    generados = 1  # el inicio
    iteracion = 0
    encontrada = False

    while pila:
        # Solo se arma el paso (y sus copias de la pila y de los visitados) si cabe en el tope.
        registrando = registro.activo
        frontera_antes = list(pila) if registrando else []

        # LIFO = Last In, First Out: sale el último nodo agregado
        actual = pila.pop()
        orden_expansion.append(actual)

        vecinos: list[Estado] = []
        agregados: list[Estado] = []
        if actual != objetivo:
            vecinos = [vecino for vecino, _costo in espacio.vecinos(actual)]
            # reversed(): [B, C] -> se agrega C y luego B, así B queda arriba y sale primero
            for vecino in reversed(vecinos):
                # Si el vecino no ha sido visitado: se marca y va a la CIMA de la pila
                if vecino not in padre:
                    padre[vecino] = actual
                    pila.append(vecino)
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
                    frontera_despues=list(pila),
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
