"""Búsqueda A* sobre cualquier ``EspacioBusqueda``.

No está en los notebooks de clase; es UCS con una heurística y sigue las mismas
convenciones (diseño §6.2) para que las tablas se lean igual:

- cola de prioridad con ``heapq`` ordenada por ``(f, h, nodo, g)`` con ``f = g + h``: sale
  la entrada de menor f; a igual f, la de menor h (la más cercana a la meta); a igual h, la
  del menor nodo (alfabético en un grafo, por ``(fila, columna)`` en un laberinto) y, a
  igual nodo, la de menor g (importa solo si h es infinita, porque entonces todas las
  entradas del nodo tienen la misma f). Nunca se compara un estado con un número;
- el desempate por h va antes que el de nombre porque, si no, A* no ayuda en un laberinto
  abierto: ahí toda celda vale la misma f (g + Manhattan es la distancia total) y, ordenadas
  por nombre, A* las expandería todas por filas igual que UCS (400 de 400 celdas en un
  laberinto libre de 20 x 20). Con h sale primero la más cercana a la meta y A* sigue un
  camino directo (39 celdas). Las demás convenciones (el nombre desempata cuando f y h
  empatan) no cambian;
- por dentro cada entrada es ``(f, h, nodo, g, (f, nodo))``: el heap ordena por los cuatro
  primeros (el par del final nunca decide, porque dos entradas del mismo nodo tienen g
  distinto) y ese par es el mismo objeto que se copia a las fronteras de la tabla, así que
  cada copia de la cola guarda referencias y no pares nuevos. Las fronteras de la tabla son
  las entradas ordenadas con esa misma clave, mostradas como pares ``(f, nodo)``: van en el
  orden en que saldrían de la cola, así que la primera es siempre la que se extrae, pero a
  igual f no están ordenadas por nombre (la de menor h va antes);
- ``mejor_g`` guarda el menor g conocido de cada nodo y ``padre`` el nodo desde el que se
  llegó con ese g. Un vecino se agrega a la cola cuando es nuevo o cuando se le encuentra
  un g estrictamente menor, aunque ya se haya expandido: esa es la reapertura. El nodo
  vuelve a la cola, se expande otra vez con el g menor y propaga la mejora a sus vecinos.
  Con una h admisible pero no consistente un nodo puede expandirse antes de conocer su
  mejor g, y sin reabrirlo A* devolvería una ruta que no es la óptima;
- la entrada de un nodo cuyo g ya mejoró queda obsoleta: al extraerla se ignora. No es una
  iteración (no consume número ni es una fila de la tabla) y se anota en ``notas`` como
  ``Entrada ignorada: E con f 9 (g 6)``;
- el objetivo se prueba al extraerlo de la cola, y esa extracción cuenta como una expansión
  aunque el objetivo no se expanda. ``generados`` cuenta cada entrada que se mete a la
  cola, la del inicio y las reaperturas incluidas.

Un nodo reabierto aparece otra vez en ``orden_expansion`` (las expansiones son los nodos
extraídos y procesados) y tiene su propia fila en la tabla, pero la columna ``Visitados``
lista cada nodo una sola vez, en el orden de su primera expansión. Una nota cuenta los
nodos reabiertos.

Un nodo sin h declarada se trata como h = ∞, salvo el objetivo, cuya h es 0 (ver
``HeuristicaConsultada``, la misma que usa Greedy): con ∞ sus entradas valen f = ∞ y A*
solo las extrae cuando no queda nada con f finita.

A* solo es correcto con costos no negativos: con una arista negativa en un ciclo, la
reapertura mejoraría el mismo nodo una y otra vez sin terminar. Con una arista negativa (o
que no es un número) la búsqueda se corta al ir a expandir el nodo que la tiene, sin ruta,
y una nota explica por qué. La detección es al expandir: una arista negativa a la que la
búsqueda no llega no la detiene.
"""
import heapq

from integradora.busqueda.espacio import EspacioBusqueda, Estado
from integradora.busqueda.resultado import (
    PREFIJO_ENTRADA_IGNORADA,
    HeuristicaConsultada,
    Paso,
    RegistroDePasos,
    ResultadoBusqueda,
    formatear_numero,
    problemas_de_entrada,
    resultado_entrada_invalida,
    resultado_final,
)

NOMBRE = "A*"

# Cuántos nombres de nodos reabiertos se escriben en su nota; el resto se cuenta ("y N más").
MAX_NOMBRES_REABIERTOS = 5


def _nota_de_reaperturas(espacio: EspacioBusqueda, reabiertos: dict[Estado, int]) -> str:
    """La nota de los nodos reabiertos: cuántos fueron y los primeros nombres.

    ``reabiertos`` da, de cada nodo que se expandió otra vez, cuántas veces se reabrió, en el
    orden de su primera reapertura. Si algún nodo se reabrió más de una vez, la nota añade el
    total de reaperturas (el número de nodos y el de reaperturas ya no coinciden).
    """
    nodos = list(reabiertos)
    nombres = ", ".join(espacio.nombre(nodo) for nodo in nodos[:MAX_NOMBRES_REABIERTOS])
    resto = len(nodos) - MAX_NOMBRES_REABIERTOS
    if resto > 0:
        nombres += f" y {resto} más"
    cuantos = f"{len(nodos)} nodos" if len(nodos) > 1 else "1 nodo"
    verbo = "reabrieron" if len(nodos) > 1 else "reabrió"
    total = sum(reabiertos.values())
    extra = f" ({total} reaperturas en total)" if total > len(nodos) else ""
    return f"Se {verbo} {cuantos}: {nombres}{extra}"


def a_estrella(
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    registrar: bool = True,
) -> ResultadoBusqueda:
    """Busca la ruta de menor costo de ``inicio`` a ``objetivo`` guiándose por ``f = g + h``.

    Cada ``Paso`` guarda en ``extra`` el ``g`` (el costo acumulado del nodo actual), su
    ``h``, su ``f``, su ``padre`` y el texto de la columna ``Actualización de padres``
    (``C: padre A → D``: los vecinos que entraron a la cola, con el padre que tenían y el nuevo). Su ``frontera_antes`` y su ``frontera_despues`` son la cola como lista
    de pares ``(f, nodo)`` en el orden en que saldrían de ella (por f, luego h, luego nodo),
    con las entradas obsoletas que aún no se hayan extraído;
    ``vecinos`` son todos los vecinos del nodo actual, ``agregados`` los que entraron a la
    cola (nuevos o con un g menor, aunque ya estuvieran expandidos) y ``visitados`` los nodos
    ya expandidos, cada uno una vez.

    Con ``registrar=False`` no se guardan los ``pasos`` (para medir el tiempo del
    algoritmo sin el costo de armar la tabla). Con ``registrar=True`` se guardan los
    primeros ``MAX_PASOS_REGISTRADOS``: pasado ese tope el algoritmo sigue corriendo
    completo (ruta, costo, conteos y notas no cambian) pero ya no arma más pasos, y una
    nota lo avisa (después de las de h ausente y de reaperturas, y antes de las de entradas
    ignoradas). El orden de las notas es: la del objetivo sin h, la de los nodos sin h, la de
    nodos reabiertos, la del tope de pasos, las entradas ignoradas y, si no se encontró la
    ruta, la de que no existe.

    Un ``inicio`` u ``objetivo`` que no sea un estado del espacio (o que sea una pared) no
    lanza una excepción: la búsqueda no se encuentra y las ``notas`` dicen cuál es el
    problema. Si ambos son válidos pero el espacio no tiene heurística hacia ``objetivo``
    lanza ``ValueError``: sin h(n) no hay a qué guiarse. Con una arista de costo negativo no
    se encuentra nada y nunca se cuelga (ver el docstring del módulo).
    """
    problemas = problemas_de_entrada(espacio, inicio, objetivo)
    if problemas:
        return resultado_entrada_invalida(NOMBRE, [], problemas)
    if not espacio.tiene_heuristica(objetivo):
        raise ValueError(
            f"A* necesita una heurística h(n) hacia el objetivo {espacio.nombre(objetivo)}, "
            "y este problema no la tiene."
        )

    # h de cada nodo que se evalúa, y las notas de los que no la declaran.
    calcular_h = HeuristicaConsultada(espacio, objetivo)

    # Cola de prioridad: (f, h, nodo, g, (f, nodo)). El inicio entra con g = 0.
    h_inicio = calcular_h(inicio)
    par_inicio = (0.0 + h_inicio, inicio)
    frontera: list[tuple[float, float, Estado, float, tuple[float, Estado]]] = [
        (par_inicio[0], h_inicio, inicio, 0.0, par_inicio)
    ]

    # Mejor g conocido para cada nodo
    mejor_g: dict[Estado, float] = {inicio: 0.0}

    # De qué nodo llegamos a cada uno con su mejor g, para reconstruir la ruta
    padre: dict[Estado, Estado | None] = {inicio: None}

    # Nodos ya expandidos, en el orden de su primera expansión (la columna "Visitados"), y
    # cuántas veces se reabrió cada nodo que se expandió otra vez.
    visitados: dict[Estado, None] = {}
    reabiertos: dict[Estado, int] = {}

    orden_expansion: list[Estado] = []
    notas_en_curso: list[str] = []  # entradas ignoradas y, si lo hay, el corte, en su orden
    registro = RegistroDePasos(registrar)
    generados = 1  # el inicio
    iteracion = 0
    encontrada = False
    interrumpida = False

    # La cola de la tabla, ordenada, tal como quedó al final de la iteración anterior. Mientras
    # no se extraiga una entrada obsoleta ni se deje de registrar, esa es también la cola de
    # antes de la iteración siguiente: se copia en vez de volver a ordenarla. Al empezar es la
    # entrada del inicio.
    ordenada: list[tuple[float, Estado]] | None = [par_inicio]

    while frontera:
        # Solo se arma el paso (y sus copias de la cola y de los visitados) si cabe en el tope.
        registrando = registro.activo

        # Extraer la entrada con MENOR f (a igual f, la de menor h)
        entrada = heapq.heappop(frontera)
        f_actual, h_actual, actual, g_actual, _par = entrada

        # Ignorar entradas antiguas que ya no representen el mejor g conocido: no es una
        # iteración. La cola cambió sin que haya un paso, así que su copia ordenada ya no sirve.
        if g_actual > mejor_g[actual]:
            notas_en_curso.append(
                f"{PREFIJO_ENTRADA_IGNORADA}: {espacio.nombre(actual)} con f "
                f"{formatear_numero(f_actual)} (g {formatear_numero(g_actual)})"
            )
            ordenada = None
            continue

        # La cola de antes de extraer es la de ahora más la entrada que se acaba de sacar.
        if not registrando:
            frontera_antes = []
        elif ordenada is not None:
            frontera_antes = list(ordenada)
        else:
            frontera_antes = [e[-1] for e in sorted([entrada, *frontera])]

        # Como en UCS, al llegar al objetivo se sale sin expandirlo.
        vecinos_con_costo = [] if actual == objetivo else espacio.vecinos(actual)

        # Un costo negativo (o NaN: ``not costo >= 0``) puede hacer que A* reabra un nodo
        # una y otra vez sin terminar. Se corta antes de tocar nada de esta expansión.
        invalida = next(((v, c) for v, c in vecinos_con_costo if not c >= 0), None)
        if invalida is not None:
            vecino, costo = invalida
            notas_en_curso.append(
                "A* requiere costos no negativos: la arista "
                f"{espacio.nombre(actual)} → {espacio.nombre(vecino)} cuesta "
                f"{formatear_numero(costo)}"
            )
            interrumpida = True
            break

        orden_expansion.append(actual)
        if actual in visitados:
            reabiertos[actual] = reabiertos.get(actual, 0) + 1
        else:
            visitados[actual] = None

        padre_del_actual = padre[actual]  # el de su mejor g; no cambia al expandirlo
        agregados: list[Estado] = []
        actualizaciones: list[str] = []
        for vecino, costo_arista in vecinos_con_costo:
            nuevo_g = g_actual + costo_arista

            # Si es la primera vez que vemos el nodo o encontramos una ruta más barata,
            # actualizamos (también si el nodo ya se expandió: se reabre).
            if vecino not in mejor_g or nuevo_g < mejor_g[vecino]:
                if vecino in padre and padre[vecino] != actual:  # cambia de padre
                    actualizaciones.append(
                        f"{espacio.nombre(vecino)}: padre {espacio.nombre(padre[vecino])} → "
                        f"{espacio.nombre(actual)}"
                    )
                else:
                    actualizaciones.append(
                        f"{espacio.nombre(vecino)}: padre {espacio.nombre(actual)}"
                    )
                mejor_g[vecino] = nuevo_g
                padre[vecino] = actual
                h_vecino = calcular_h(vecino)
                f_vecino = nuevo_g + h_vecino
                heapq.heappush(
                    frontera, (f_vecino, h_vecino, vecino, nuevo_g, (f_vecino, vecino))
                )
                agregados.append(vecino)
        generados += len(agregados)

        if registrando:
            ordenada = [e[-1] for e in sorted(frontera)]
            registro.agregar(
                Paso(
                    iteracion=iteracion,
                    actual=actual,
                    frontera_antes=frontera_antes,
                    vecinos=[vecino for vecino, _costo in vecinos_con_costo],
                    agregados=agregados,
                    frontera_despues=ordenada,
                    visitados=list(visitados),
                    extra={
                        "g": g_actual,
                        "h": h_actual,
                        "f": f_actual,
                        "padre": padre_del_actual,
                        "Actualización de padres": ", ".join(actualizaciones),
                    },
                )
            )
        else:
            ordenada = None
            registro.omitir()

        if actual == objetivo:
            encontrada = True
            break
        iteracion += 1

    # Las notas de h ausente y la de reaperturas van antes de las de entradas ignoradas (y de
    # la del tope de pasos, que ``resultado_final`` coloca delante de la primera entrada
    # ignorada).
    notas = calcular_h.notas()
    if reabiertos:
        notas.append(_nota_de_reaperturas(espacio, reabiertos))
    notas.extend(notas_en_curso)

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
        interrumpida=interrumpida,
    )
