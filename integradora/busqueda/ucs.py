"""Búsqueda de costo uniforme (UCS) sobre cualquier ``EspacioBusqueda``.

Copia la lógica del notebook de clase ``semana_6_clase_3_ucs.py`` para que las
tablas coincidan con las de clase:

- cola de prioridad con ``heapq`` de pares ``(costo acumulado, nodo)``: sale el de
  menor costo y, a igual costo, el de menor nodo (alfabético en un grafo, por
  ``(fila, columna)`` en un laberinto). Nunca se compara un estado con un número;
- ``mejor_costo`` guarda el menor costo conocido de cada nodo y ``padre`` el nodo
  desde el que se llegó con ese costo. Un vecino se agrega a la cola cuando es nuevo
  o cuando se le encuentra un camino estrictamente más barato (el costo mejora);
- la entrada de un nodo cuyo costo ya mejoró queda obsoleta: al extraerla se ignora.
  No es una iteración (no consume número ni es una fila de la tabla) y se anota en
  ``notas`` como ``Entrada ignorada: E con costo 9``;
- el objetivo se prueba al extraerlo de la cola, y esa extracción cuenta como una
  expansión aunque el objetivo no se expanda. ``generados`` cuenta cada entrada que
  se mete a la cola, la del inicio incluida.

UCS solo es correcto con costos no negativos. Con una arista negativa (o que no es un
número) no se puede garantizar que termine, así que la búsqueda se corta al generar
esa arista, sin ruta, y una nota explica por qué. La detección es al generarla: una
arista negativa a la que la búsqueda no llega no la detiene.
"""
import heapq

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

NOMBRE = "UCS"


def ucs(
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    registrar: bool = True,
) -> ResultadoBusqueda:
    """Busca la ruta de menor costo de ``inicio`` a ``objetivo``.

    Cada ``Paso`` guarda en ``extra`` ``g`` (el costo acumulado del nodo actual),
    ``mejor_costo`` (una copia del mapa de mejores costos conocidos tras ese paso) y
    ``padre`` (el del nodo actual) y los textos de las columnas ``Vecinos con nuevo costo`` y
    ``Actualización de costos y padres`` (``E: 9 → 6 (padre B → C)``: los vecinos descubiertos o
    mejorados, con el padre que tenían y el que tienen ahora). Su
    ``frontera_antes`` y su ``frontera_despues`` son la cola como lista ordenada de
    ``(g, nodo)`` (el ``sorted(frontera)`` del notebook), con las entradas obsoletas
    que aún no se hayan extraído; ``visitados`` son los nodos ya expandidos.

    Con ``registrar=False`` no se guardan los ``pasos`` (para medir el tiempo del
    algoritmo sin el costo de armar la tabla). Con ``registrar=True`` se guardan los
    primeros ``MAX_PASOS_REGISTRADOS``: cada paso lleva una copia de ``mejor_costo``,
    así que sin tope la memoria crece con el cuadrado del número de nodos. Pasado ese
    tope el algoritmo sigue corriendo completo (ruta, costo, conteos y notas de
    entradas ignoradas no cambian) pero ya no arma más pasos, y una nota lo avisa
    (antes de las de entradas ignoradas). Un ``inicio`` u ``objetivo`` que no sea un
    estado del espacio (o que sea una pared) no lanza una excepción: la búsqueda no se
    encuentra y las ``notas`` dicen cuál es el problema. Con una arista de costo
    negativo no se encuentra nada y nunca se cuelga (ver el docstring del módulo).
    """
    problemas = problemas_de_entrada(espacio, inicio, objetivo)
    if problemas:
        return resultado_entrada_invalida(NOMBRE, [], problemas)

    notas: list[str] = []

    # Cola de prioridad: (costo_acumulado, nodo)
    frontera: list[tuple[float, Estado]] = [(0.0, inicio)]

    # Mejor costo conocido para cada nodo
    mejor_costo: dict[Estado, float] = {inicio: 0.0}

    # De qué nodo llegamos a cada uno con su mejor costo, para reconstruir la ruta
    padre: dict[Estado, Estado | None] = {inicio: None}

    orden_expansion: list[Estado] = []
    registro = RegistroDePasos(registrar)
    generados = 1  # el inicio
    iteracion = 0
    encontrada = False
    interrumpida = False

    while frontera:
        # Solo se arma el paso (y sus copias de la cola, de los visitados y de
        # ``mejor_costo``) si cabe en el tope.
        registrando = registro.activo
        frontera_antes = sorted(frontera) if registrando else []

        # Extraer el nodo con MENOR costo acumulado
        costo_actual, actual = heapq.heappop(frontera)

        # Ignorar entradas antiguas que ya no representen el mejor costo conocido
        if costo_actual > mejor_costo[actual]:
            notas.append(
                f"{PREFIJO_ENTRADA_IGNORADA}: {espacio.nombre(actual)} con costo "
                f"{formatear_numero(costo_actual)}"
            )
            continue

        # Como en el notebook, al llegar al objetivo se sale sin expandirlo.
        vecinos_con_costo = [] if actual == objetivo else espacio.vecinos(actual)

        # Un costo negativo (o NaN: ``not costo >= 0``) puede hacer que UCS mejore un nodo
        # una y otra vez sin terminar. Se corta antes de tocar nada de esta expansión.
        invalida = next(((v, c) for v, c in vecinos_con_costo if not c >= 0), None)
        if invalida is not None:
            vecino, costo = invalida
            notas.append(
                "UCS requiere costos no negativos: la arista "
                f"{espacio.nombre(actual)} → {espacio.nombre(vecino)} cuesta "
                f"{formatear_numero(costo)}"
            )
            interrumpida = True
            break

        orden_expansion.append(actual)
        padre_del_actual = padre[actual]  # el que le dio su mejor costo; no cambia al expandirlo

        agregados: list[Estado] = []
        nuevos_costos: dict[Estado, float] = {}
        actualizaciones: list[str] = []
        for vecino, costo_arista in vecinos_con_costo:
            nuevo_costo = costo_actual + costo_arista
            nuevos_costos[vecino] = nuevo_costo

            # Si es la primera vez que vemos el nodo o encontramos una ruta más barata,
            # actualizamos
            if vecino not in mejor_costo or nuevo_costo < mejor_costo[vecino]:
                costo_anterior = mejor_costo.get(vecino)
                padre_anterior = padre.get(vecino)
                mejor_costo[vecino] = nuevo_costo
                padre[vecino] = actual
                heapq.heappush(frontera, (nuevo_costo, vecino))
                agregados.append(vecino)
                destino = espacio.nombre(vecino)
                nombre_actual = espacio.nombre(actual)
                if costo_anterior is None:
                    actualizaciones.append(
                        f"{destino}: {formatear_numero(nuevo_costo)} (padre {nombre_actual})"
                    )
                else:
                    # El padre solo se muestra cambiado si cambió (un nodo reabierto puede mejorar
                    # su costo con el mismo padre).
                    cambio = (
                        nombre_actual
                        if padre_anterior == actual
                        else f"{espacio.nombre(padre_anterior)} → {nombre_actual}"
                    )
                    actualizaciones.append(
                        f"{destino}: {formatear_numero(costo_anterior)} → "
                        f"{formatear_numero(nuevo_costo)} (padre {cambio})"
                    )
        generados += len(agregados)

        if registrando:
            registro.agregar(
                Paso(
                    iteracion=iteracion,
                    actual=actual,
                    frontera_antes=frontera_antes,
                    vecinos=[vecino for vecino, _costo in vecinos_con_costo],
                    agregados=agregados,
                    frontera_despues=sorted(frontera),
                    visitados=list(orden_expansion),
                    extra={
                        "g": costo_actual,
                        "padre": padre_del_actual,
                        "mejor_costo": dict(mejor_costo),
                        "Vecinos con nuevo costo": nuevos_costos,
                        "Actualización de costos y padres": ", ".join(actualizaciones),
                    },
                )
            )
        else:
            registro.omitir()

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
        interrumpida=interrumpida,
    )
