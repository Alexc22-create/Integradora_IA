"""Búsqueda voraz primero el mejor (Greedy Best-First) sobre cualquier ``EspacioBusqueda``.

No está en los notebooks de clase; sigue las convenciones de BFS, DFS y UCS (diseño §6.2)
para que las tablas se lean igual:

- cola de prioridad con ``heapq`` de entradas ``(h, nodo, padre)``: sale la de menor h(n)
  y, a igual h, la del menor nodo (alfabético en un grafo, por ``(fila, columna)`` en un
  laberinto) y, a igual nodo, la del menor padre. Nunca se compara un estado con un número:
  solo el primer ``padre`` (el del inicio) es ``None``, y esa entrada está sola en la cola.
  Por dentro cada entrada es ``((h, nodo), padre)``: ordena igual que la tripleta, y el par
  ``(h, nodo)`` es el mismo objeto que se copia a las fronteras de la tabla, así que cada
  copia de la cola guarda referencias y no pares nuevos (con un grafo de 2000 nodos y 20 000
  aristas la memoria baja de unos 860 MB a unos 130 MB);
- Greedy solo mira h(n), nunca el costo acumulado, así que no garantiza la ruta de menor
  costo (ni la de menos pasos) y, a diferencia de UCS, funciona igual con costos negativos:
  termina siempre, porque cada nodo se expande una sola vez;
- un nodo se marca como expandido al extraerlo de la cola (no al meterlo): el mismo nodo
  puede estar varias veces en la cola, una por cada nodo desde el que se le alcanzó antes
  de expandirlo. Los vecinos ya expandidos no se agregan; los demás sí, aunque ya haya
  otra entrada suya en la cola;
- la entrada de un nodo ya expandido se ignora al extraerla. No es una iteración (no
  consume número ni es una fila de la tabla) y se anota en ``notas`` como
  ``Entrada ignorada: D con h 5 (desde C)``;
- el padre de un nodo es el de la entrada que se extrajo (no el de la primera ni el de la
  última que se agregó), y de ahí sale la ruta;
- el objetivo se prueba al extraerlo de la cola, y esa extracción cuenta como una
  expansión aunque el objetivo no se expanda. ``generados`` cuenta cada entrada que se
  mete a la cola, la del inicio incluida.

Un nodo sin h declarada (un grafo puede declararla solo para algunos nodos) se trata como
h = ∞: sale de la cola después de todos los que sí la tienen. Una sola nota lo dice, con
los primeros nombres afectados.
"""
import heapq
import math

from integradora.busqueda.espacio import EspacioBusqueda, Estado
from integradora.busqueda.resultado import (
    PREFIJO_ENTRADA_IGNORADA,
    Paso,
    RegistroDePasos,
    ResultadoBusqueda,
    formatear_numero,
    problemas_de_entrada,
    resultado_entrada_invalida,
    resultado_final,
)

NOMBRE = "Greedy"
PREFIJO_SIN_H = "Sin h declarada (se trata como infinita): "

# Cuántos nombres de nodos sin h se escriben en su nota; el resto se cuenta ("y N más").
MAX_NOMBRES_SIN_H = 5


def greedy(
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    registrar: bool = True,
) -> ResultadoBusqueda:
    """Busca una ruta de ``inicio`` a ``objetivo`` expandiendo siempre el nodo de menor h.

    Cada ``Paso`` guarda en ``extra`` la ``h`` del nodo actual. Su ``frontera_antes`` y su
    ``frontera_despues`` son la cola como lista ordenada de pares ``(h, nodo)``, con las
    entradas repetidas que aún no se hayan extraído (el padre de cada entrada no se
    muestra); ``vecinos`` son todos los vecinos del nodo actual, ``agregados`` los que no
    estaban expandidos y entraron a la cola, y ``visitados`` los nodos ya expandidos.

    Con ``registrar=False`` no se guardan los ``pasos`` (para medir el tiempo del
    algoritmo sin el costo de armar la tabla). Con ``registrar=True`` se guardan los
    primeros ``MAX_PASOS_REGISTRADOS``: pasado ese tope el algoritmo sigue corriendo
    completo (ruta, costo, conteos y notas no cambian) pero ya no arma más pasos, y una
    nota lo avisa (después de la de h ausente y antes de las de entradas ignoradas).

    Un ``inicio`` u ``objetivo`` que no sea un estado del espacio (o que sea una pared) no
    lanza una excepción: la búsqueda no se encuentra y las ``notas`` dicen cuál es el
    problema. Si ambos son válidos pero el espacio no tiene heurística hacia ``objetivo``
    lanza ``ValueError``: sin h(n) no hay a qué ser voraz.
    """
    problemas = problemas_de_entrada(espacio, inicio, objetivo)
    if problemas:
        return resultado_entrada_invalida(NOMBRE, [], problemas)
    if not espacio.tiene_heuristica(objetivo):
        raise ValueError(
            f"Greedy necesita una heurística h(n) hacia el objetivo {espacio.nombre(objetivo)}, "
            "y este problema no la tiene."
        )

    # h de cada nodo que se ha evaluado (un nodo sin h declarada vale infinito) y los
    # nodos sin h, en el orden en que se evaluaron por primera vez.
    h_de: dict[Estado, float] = {}
    sin_h: list[Estado] = []

    def calcular_h(nodo: Estado) -> float:
        if nodo not in h_de:
            valor = espacio.heuristica(nodo, objetivo)
            if valor is None:
                sin_h.append(nodo)
                valor = math.inf
            h_de[nodo] = valor
        return h_de[nodo]

    # Cola de prioridad: ((h, nodo), padre). El inicio no tiene padre.
    frontera: list[tuple[tuple[float, Estado], Estado | None]] = [
        ((calcular_h(inicio), inicio), None)
    ]

    # De qué nodo se llegó a cada nodo expandido, para reconstruir la ruta. Sus llaves son
    # los nodos ya expandidos, en el orden en que se expandieron.
    padre: dict[Estado, Estado | None] = {}

    orden_expansion: list[Estado] = []
    ignoradas: list[str] = []
    registro = RegistroDePasos(registrar)
    generados = 1  # el inicio
    iteracion = 0
    encontrada = False

    while frontera:
        # Solo se arma el paso (y sus copias de la cola y de los visitados) si cabe en el tope.
        registrando = registro.activo

        # Extraer la entrada con MENOR h
        par_actual, padre_de_entrada = heapq.heappop(frontera)
        h_actual, actual = par_actual

        # Una entrada de un nodo que ya se expandió no es una iteración: se ignora.
        if actual in padre:
            ignoradas.append(
                f"{PREFIJO_ENTRADA_IGNORADA}: {espacio.nombre(actual)} con h "
                f"{formatear_numero(h_actual)} (desde {espacio.nombre(padre_de_entrada)})"
            )
            continue

        # La cola de antes de extraer es la de ahora más la entrada que se acaba de sacar.
        frontera_antes = (
            sorted([par_actual, *(par for par, _padre in frontera)]) if registrando else []
        )

        # El nodo se marca como expandido al extraerlo; su padre es el de esa entrada.
        padre[actual] = padre_de_entrada
        orden_expansion.append(actual)

        # Como en BFS y UCS, al llegar al objetivo se sale sin expandirlo.
        vecinos: list[Estado] = []
        agregados: list[Estado] = []
        if actual != objetivo:
            vecinos = [vecino for vecino, _costo in espacio.vecinos(actual)]
            for vecino in vecinos:
                # Un vecino ya expandido no vuelve a la cola; uno que no, sí, aunque ya
                # tenga otra entrada: la repetida se ignorará al extraerla.
                if vecino not in padre:
                    heapq.heappush(frontera, ((calcular_h(vecino), vecino), actual))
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
                    frontera_despues=sorted(par for par, _padre in frontera),
                    visitados=list(orden_expansion),
                    extra={"h": h_actual},
                )
            )
        else:
            registro.omitir()

        if actual == objetivo:
            encontrada = True
            break
        iteracion += 1

    # La nota de h ausente va antes de las de entradas ignoradas (y de la del tope de pasos,
    # que ``resultado_final`` coloca delante de la primera entrada ignorada).
    notas = []
    if sin_h:
        nombres = ", ".join(espacio.nombre(nodo) for nodo in sin_h[:MAX_NOMBRES_SIN_H])
        resto = len(sin_h) - MAX_NOMBRES_SIN_H
        notas.append(PREFIJO_SIN_H + nombres + (f" y {resto} más" if resto > 0 else ""))
    notas.extend(ignoradas)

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
