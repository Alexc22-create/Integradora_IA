"""Dibujo de grafos y árboles, con la ruta y el orden de expansión de una búsqueda.

``calcular_layout`` decide dónde va cada nodo y ``dibujar_grafo`` arma la figura.
Nada aquí lanza una excepción por un dato raro (un nodo que no existe, una ruta
vacía, un resultado de otro tipo de problema): se ignora lo que no encaja y se dibuja
el resto.

Todos los nodos van en UNA sola colección de matplotlib (``fig.axes[0].collections[0]``),
con un color por nodo en el orden de ``adyacencia``. Resaltar el inicio, el objetivo o
la ruta cambia colores; nunca crea otra colección de nodos.
"""
import math
from collections import deque

import networkx as nx
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from integradora.busqueda.resultado import ResultadoBusqueda
from integradora.datos.modelos import ProblemaGrafo
from integradora.visual.estilo import (
    COLOR_ACTUAL,
    COLOR_ARISTA,
    COLOR_BORDE,
    COLOR_EXPLORADO,
    COLOR_FRONTERA,
    COLOR_INICIO,
    COLOR_NODO,
    COLOR_OBJETIVO,
    COLOR_RUTA,
    FRACCION_ALTO_EJE,
    MAX_ARISTAS_DETALLE,
    MAX_NODOS_DETALLE,
    agregar_leyenda,
    nueva_figura,
    texto_seguro,
    titular,
)
from integradora.visual.pasos import Situacion, aviso_del_paso, situacion_del_paso

# Semilla fija: el mismo grafo se dibuja siempre igual.
SEMILLA_LAYOUT = 42

# Curvatura (``rad`` de matplotlib) de las flechas cuando hay aristas en ambos sentidos.
RADIO_CURVA = 0.15

# Figura: 10 pulgadas de ancho y, de alto, 7 (o más si una capa del layout por capas tiene
# tantos nodos que no cabrían: ``ALTO_POR_NODO_DE_CAPA`` por nodo de la capa más poblada,
# con tope en ``ALTO_MAXIMO``). Los ejes dejan ``MARGEN_EJES`` de aire a cada lado.
ANCHO_FIGURA = 10.0
ALTO_FIGURA = 7.0
ALTO_MAXIMO = 14.0
ALTO_POR_NODO_DE_CAPA = 0.6
MARGEN_EJES = 0.12

# Un nodo ocupa como mucho ``FRACCION_DE_PASO`` del paso entre dos nodos vecinos de una
# capa (con su borde de hasta ``GROSOR_BORDE_RUTA`` puntos); el texto nunca baja de
# ``LETRA_MINIMA`` puntos ni el nodo de ``TAMANO_MINIMO`` puntos².
FRACCION_DE_PASO = 0.85
GROSOR_BORDE_RUTA = 2.8
LETRA_MINIMA = 5
TAMANO_MINIMO = 4.0

Punto = tuple[float, float]


# ---------------------------------------------------------------------------
# Grafo de networkx
# ---------------------------------------------------------------------------


def _nodos(problema: ProblemaGrafo) -> list[str]:
    """Nodos en el orden de ``adyacencia``: primero las llaves y luego los destinos
    que no son llave (un destino sin entrada propia también es un nodo)."""
    nodos = dict.fromkeys(problema.adyacencia)
    for destinos in problema.adyacencia.values():
        nodos.update(dict.fromkeys(destinos))
    return list(nodos)


def _construir(problema: ProblemaGrafo, nodos: list[str]) -> nx.Graph:
    """Grafo de networkx con los nodos en orden. El costo va en el atributo ``costo``
    (no en ``weight``) para que ningún layout lo tome como fuerza de atracción."""
    grafo = nx.DiGraph() if problema.dirigido else nx.Graph()
    grafo.add_nodes_from(nodos)
    for origen, destinos in problema.adyacencia.items():
        for destino, costo in destinos.items():
            if not grafo.has_edge(origen, destino):
                grafo.add_edge(origen, destino, costo=costo)
    return grafo


def _formato(valor: object) -> str:
    """Número sin decimales sobrantes (``2`` y no ``2.0``); lo que no es número, tal cual."""
    try:
        return f"{valor:g}"
    except (TypeError, ValueError):
        return str(valor)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _punto(coordenadas) -> Punto:
    """Par de ``float`` de Python (los layouts de networkx devuelven arreglos de numpy)."""
    return (float(coordenadas[0]), float(coordenadas[1]))


def _es_par_finito(par: object) -> bool:
    """``par`` son dos números finitos (un entero gigante no cabe en un ``float``)."""
    try:
        x, y = par
        return math.isfinite(x) and math.isfinite(y)
    except (TypeError, ValueError, OverflowError):
        return False


def _posiciones_dadas(problema: ProblemaGrafo, nodos: list[str]) -> dict[str, Punto]:
    """Posiciones del problema que sirven: de un nodo que existe y con dos números finitos."""
    declaradas = problema.posiciones or {}
    return {
        nodo: _punto(declaradas[nodo])
        for nodo in nodos
        if nodo in declaradas and _es_par_finito(declaradas[nodo])
    }


def _completar_posiciones(
    grafo: nx.Graph, nodos: list[str], dadas: dict[str, Punto]
) -> dict[str, Punto]:
    """Respeta las posiciones ``dadas`` y calcula las de los demás nodos.

    Hasta ``MAX_NODOS_DETALLE`` nodos, ``spring_layout`` con las dadas fijas. Con más,
    los que faltan van en un círculo alrededor de las dadas (barato y finito).
    """
    if len(nodos) <= MAX_NODOS_DETALLE:
        calculado = nx.spring_layout(
            grafo, pos=dadas, fixed=list(dadas), seed=SEMILLA_LAYOUT, weight=None
        )
        layout = {nodo: _punto(calculado[nodo]) for nodo in nodos}
    else:
        faltan = nx.Graph()
        faltan.add_nodes_from(nodo for nodo in nodos if nodo not in dadas)
        centro_x = sum(x for x, _ in dadas.values()) / len(dadas)
        centro_y = sum(y for _, y in dadas.values()) / len(dadas)
        radio = 1.0 + max(math.hypot(x - centro_x, y - centro_y) for x, y in dadas.values())
        circulo = nx.circular_layout(faltan, scale=radio, center=(centro_x, centro_y))
        layout = {nodo: _punto(circulo[nodo]) for nodo in nodos if nodo not in dadas}
    layout.update(dadas)  # las dadas quedan exactamente como vinieron
    return {nodo: layout[nodo] for nodo in nodos}


def _elegir_raiz(problema: ProblemaGrafo, grafo: nx.Graph, nodos: list[str], inicio) -> str:
    """Raíz de las capas: ``inicio`` si es un nodo; si no, el ``inicio`` del problema; si
    no, el primer nodo sin aristas entrantes (de otro nodo); si no, el primero."""
    for candidato in (inicio, problema.inicio):
        if candidato in grafo:  # tolera valores sin hash: networkx responde False
            return candidato
    con_entrada = {
        destino
        for origen, destinos in problema.adyacencia.items()
        for destino in destinos
        if destino != origen
    }
    return next((nodo for nodo in nodos if nodo not in con_entrada), nodos[0])


def _layout_por_capas(
    problema: ProblemaGrafo, grafo: nx.Graph, nodos: list[str], inicio
) -> tuple[dict[str, Punto], int]:
    """x = profundidad BFS desde la raíz; y reparte los nodos de cada capa alrededor de 0.

    Dentro de la capa, los nodos van en el orden en que BFS los descubre (los hijos de
    un mismo padre quedan juntos); el primero arriba. Lo inalcanzable desde la raíz va
    junto en la capa siguiente a la última. Devuelve también cuántos nodos tiene la capa
    más poblada, de lo que depende el tamaño de los nodos y de la figura.
    """
    raiz = _elegir_raiz(problema, grafo, nodos, inicio)
    profundidad = {raiz: 0}
    capas = [[raiz]]
    cola = deque([raiz])
    while cola:
        nodo = cola.popleft()
        for vecino in grafo.adj[nodo]:
            if vecino not in profundidad:
                profundidad[vecino] = profundidad[nodo] + 1
                if profundidad[vecino] == len(capas):
                    capas.append([])
                capas[profundidad[vecino]].append(vecino)
                cola.append(vecino)
    inalcanzables = [nodo for nodo in nodos if nodo not in profundidad]
    if inalcanzables:
        capas.append(inalcanzables)

    layout = {}
    for x, capa in enumerate(capas):
        for i, nodo in enumerate(capa):
            layout[nodo] = (float(x), (len(capa) - 1) / 2 - i)
    return {nodo: layout[nodo] for nodo in nodos}, max(len(capa) for capa in capas)


def _layout_general(grafo: nx.Graph) -> dict[str, Punto]:
    """``spring_layout`` con semilla hasta ``MAX_NODOS_DETALLE`` nodos y círculo después.

    No se usa ``kamada_kawai_layout``: necesita scipy. Los costos no pesan en el
    layout (``weight=None``): un costo negativo o enorme lo desbarataría.
    """
    if len(grafo) <= MAX_NODOS_DETALLE:
        calculado = nx.spring_layout(grafo, seed=SEMILLA_LAYOUT, weight=None)
    else:
        calculado = nx.circular_layout(grafo)
    return {nodo: _punto(calculado[nodo]) for nodo in grafo}


def _layout(
    problema: ProblemaGrafo, grafo: nx.Graph, nodos: list[str], inicio
) -> tuple[dict[str, Punto], int]:
    """Layout y nodos de la capa más poblada (0 si el layout no es por capas)."""
    dadas = _posiciones_dadas(problema, nodos)
    if len(dadas) == len(nodos):
        return dadas, 0
    if dadas:
        return _completar_posiciones(grafo, nodos, dadas), 0
    por_capas = problema.tipo == "arbol" or (
        problema.dirigido and nx.is_directed_acyclic_graph(grafo)
    )
    if por_capas:
        return _layout_por_capas(problema, grafo, nodos, inicio)
    return _layout_general(grafo), 0


def calcular_layout(problema: ProblemaGrafo, inicio: str | None = None) -> dict[str, Punto]:
    """Posición ``(x, y)`` de cada nodo, en el orden de ``adyacencia``.

    1. Si el problema trae ``posiciones`` de todos los nodos, esas.
    2. Si solo trae de algunos, se respetan y el resto se calcula.
    3. Árbol o grafo dirigido sin ciclos: capas por profundidad BFS (x) desde ``inicio``
       o, si no es un nodo, desde el inicio del problema o la raíz.
    4. En otro caso, ``spring_layout`` (círculo con más de 150 nodos).

    Es determinista y no lanza excepciones: un grafo vacío da ``{}``.
    """
    nodos = _nodos(problema)
    if not nodos:
        return {}
    return _layout(problema, _construir(problema, nodos), nodos, inicio)[0]


# ---------------------------------------------------------------------------
# Dibujo
# ---------------------------------------------------------------------------


def _alto_de_figura(mayor_capa: int) -> float:
    """Alto de la figura: el de siempre, o más si hay una capa con muchos nodos."""
    return min(ALTO_MAXIMO, max(ALTO_FIGURA, ALTO_POR_NODO_DE_CAPA * mayor_capa))


def _paso_vertical(mayor_capa: int, alto: float) -> float:
    """Puntos entre dos nodos vecinos de la capa más poblada, con el tamaño final de la
    figura (los nodos de una capa están a 1.0 en y y el eje deja ``MARGEN_EJES`` a cada lado)."""
    puntos_de_eje = alto * FRACCION_ALTO_EJE * 72
    return puntos_de_eje / ((mayor_capa - 1) * (1 + 2 * MARGEN_EJES))


def _dimensiones(
    cantidad: int, mayor_capa: int = 0, alto: float = ALTO_FIGURA, lineas: int = 1
) -> tuple[float, int]:
    """(tamaño del nodo en puntos², tamaño de letra) según cuántos nodos hay y, en un
    layout por capas, cuántos tiene la capa más poblada.

    El tamaño sale del número de nodos, pero un nodo nunca pasa del paso entre vecinos de
    su capa (así no se encima con el de al lado) y la letra se reduce hasta que caben las
    ``lineas`` de la etiqueta en ese paso. Sin capas (``mayor_capa`` 0 o 1) no hay tope.
    """
    if cantidad <= 12:
        tamano, letra = 2600.0, 10
    elif cantidad <= 30:
        tamano, letra = 2000.0, 9
    elif cantidad <= 60:
        tamano, letra = 1100.0, 7
    elif cantidad <= MAX_NODOS_DETALLE:
        tamano, letra = 600.0, 6
    else:
        tamano, letra = 20000.0 / cantidad, 0
    if mayor_capa > 1:
        paso = _paso_vertical(mayor_capa, alto)
        diametro = max(0.0, FRACCION_DE_PASO * paso - GROSOR_BORDE_RUTA)
        tamano = min(tamano, diametro**2)
        if letra:
            letra = min(letra, max(LETRA_MINIMA, int(paso / (1.3 * lineas))))
    return max(tamano, TAMANO_MINIMO), letra


def _numeros_de_visita(
    resultado: ResultadoBusqueda | None, hasta: int | None = None
) -> dict[str, int]:
    """``{nodo: n}``, con n = posición del nodo en ``orden_expansion`` más uno.

    Con ``hasta`` solo cuentan las primeras ``hasta`` expansiones (el paso a paso).
    """
    visitas: dict[str, int] = {}
    orden = (resultado.orden_expansion if resultado else None) or []
    for n, estado in enumerate(orden[:hasta], start=1):
        if isinstance(estado, str):
            visitas.setdefault(estado, n)
    return visitas


def _ruta_en_el_grafo(
    resultado: ResultadoBusqueda | None, grafo: nx.Graph
) -> tuple[set[str], list[tuple[str, str]]]:
    """Nodos de la ruta que existen y aristas de la ruta que existen (de dos nodos
    consecutivos de la ruta, unidos por una arista). Lo demás se ignora."""
    ruta = (resultado.ruta if resultado else None) or []
    nodos = {nodo for nodo in ruta if nodo in grafo}
    aristas = [
        (origen, destino)
        for origen, destino in zip(ruta, ruta[1:])
        if origen in grafo and destino in grafo and grafo.has_edge(origen, destino)
    ]
    return nodos, aristas


def _etiquetas(
    problema: ProblemaGrafo,
    nodos: list[str],
    visitas: dict[str, int],
    mostrar_h: bool,
) -> dict[str, str]:
    """Texto de cada nodo: ``nombre``, y debajo ``visita=n`` y ``h=valor`` si aplican."""
    valores = problema.heuristica.valores if mostrar_h and problema.heuristica else {}
    etiquetas = {}
    for nodo in nodos:
        lineas = [str(nodo)]
        if nodo in visitas:
            lineas.append(f"visita={visitas[nodo]}")
        if nodo in valores:
            lineas.append(f"h={_formato(valores[nodo])}")
        etiquetas[nodo] = "\n".join(lineas)
    return etiquetas


def _radio_de_curvatura(grafo: nx.Graph) -> float:
    """Curvatura de las flechas: rectas (0), salvo que haya aristas en ambos sentidos
    (A→B y B→A), que se curvan un poco para que no se encimen."""
    reciprocas = grafo.is_directed() and any(
        origen != destino and grafo.has_edge(destino, origen) for origen, destino in grafo.edges()
    )
    return RADIO_CURVA if reciprocas else 0.0


def _dibujar_aristas(
    grafo: nx.Graph,
    layout: dict[str, Punto],
    ax: Axes,
    aristas_ruta: list[tuple[str, str]],
    tam_nodo: float,
    con_flechas: bool,
) -> None:
    """Aristas grises y, aparte, las de la ruta en rojo y más gruesas (cada una una vez).

    Con flechas (grafo dirigido pequeño) se dibuja un ``FancyArrowPatch`` por arista; sin
    ellas, una única ``LineCollection`` por grupo, que es lo que aguanta miles de aristas.
    """
    clave = (lambda u, v: (u, v)) if grafo.is_directed() else (lambda u, v: frozenset((u, v)))
    en_ruta = {clave(u, v) for u, v in aristas_ruta}
    otras = [(u, v) for u, v in grafo.edges() if clave(u, v) not in en_ruta]
    opciones = {"ax": ax, "node_size": tam_nodo, "arrows": con_flechas}
    if con_flechas:
        estilo = f"arc3,rad={_radio_de_curvatura(grafo)}"
        punta = min(16, max(6, round(0.6 * math.sqrt(tam_nodo))))  # nunca mayor que el nodo
        opciones.update(arrowstyle="-|>", arrowsize=punta, connectionstyle=estilo)
    for lista, color, ancho in ((otras, COLOR_ARISTA, 1.3), (aristas_ruta, COLOR_RUTA, 3.2)):
        if lista:
            nx.draw_networkx_edges(
                grafo, layout, edgelist=lista, edge_color=color, width=ancho, **opciones
            )


def _dibujar_costos(
    grafo: nx.Graph, layout: dict[str, Punto], ax: Axes, tam_letra: int, tam_nodo: float
) -> None:
    """Costo de cada arista sobre su punto medio (sobre la curva, si las flechas se curvan).

    Se colocan a mano con ``ax.text`` y no con ``nx.draw_networkx_edge_labels``: esta lanza
    ``ValueError`` si una arista mide casi cero (dos nodos en la misma posición o muy
    juntos), y un dato así no debe romper el dibujo. Un lazo lleva su costo sobre el nodo.
    """
    ax.get_xlim()  # fuerza el cálculo de los límites: transData ya es la definitiva
    pantalla = ax.transData
    radio = _radio_de_curvatura(grafo)
    radio_nodo = math.sqrt(tam_nodo) / 2 * ax.figure.dpi / 72  # en píxeles
    for origen, destino, costo in grafo.edges(data="costo"):
        (x1, y1), (x2, y2) = pantalla.transform([layout[origen], layout[destino]])
        if origen == destino:
            x, y = x1, y1 + 1.8 * radio_nodo
        else:  # punto medio de la curva de matplotlib "arc3", que se calcula en pantalla
            x = (x1 + x2) / 2 + 0.5 * radio * (y2 - y1)
            y = (y1 + y2) / 2 - 0.5 * radio * (x2 - x1)
        x, y = pantalla.inverted().transform((x, y))
        ax.text(
            x, y, texto_seguro(_formato(costo)), ha="center", va="center",
            fontsize=max(tam_letra - 1, 6),
            color="#333333", bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"},
        )


def _estilo_de_nodos(
    nodos: list[str],
    inicio,
    objetivo,
    nodos_ruta: set[str],
    situacion: Situacion | None = None,
) -> tuple[list[str], list[str], list[float]]:
    """Relleno, borde y grosor del borde de cada nodo, en el orden de ``nodos``.

    El inicio y el objetivo tienen relleno propio (el inicio gana si coinciden); el resto
    de la ruta va relleno de rojo. Todo nodo de la ruta, incluidos el inicio y el
    objetivo, lleva además el borde rojo y grueso.

    En el paso a paso (``situacion``) el nodo actual gana a todo; después van el inicio y
    el objetivo, y luego la frontera y lo ya expandido.
    """
    rellenos, bordes, grosores = [], [], []
    for nodo in nodos:
        if situacion is not None and nodo == situacion.actual:
            rellenos.append(COLOR_ACTUAL)
        elif nodo == inicio:
            rellenos.append(COLOR_INICIO)
        elif nodo == objetivo:
            rellenos.append(COLOR_OBJETIVO)
        elif nodo in nodos_ruta:
            rellenos.append(COLOR_RUTA)
        elif situacion is not None and nodo in situacion.frontera:
            rellenos.append(COLOR_FRONTERA)
        elif situacion is not None and nodo in situacion.explorados:
            rellenos.append(COLOR_EXPLORADO)
        else:
            rellenos.append(COLOR_NODO)
        bordes.append(COLOR_RUTA if nodo in nodos_ruta else COLOR_BORDE)
        grosores.append(GROSOR_BORDE_RUTA if nodo in nodos_ruta else 1.0)
    return rellenos, bordes, grosores


def _entradas_de_leyenda(
    grafo: nx.Graph,
    inicio,
    objetivo,
    nodos_ruta: set[str],
    situacion: Situacion | None = None,
) -> list[tuple[str, str]]:
    """Solo lo que aparece en el dibujo: inicio, objetivo y ruta; en el paso a paso, los
    tres colores del paso (siempre, porque explican cómo leer la figura)."""
    entradas = []
    if inicio in grafo:
        entradas.append(("Inicio", COLOR_INICIO))
    if objetivo in grafo:
        entradas.append(("Objetivo", COLOR_OBJETIVO))
    if situacion is not None:
        entradas += [
            ("Actual", COLOR_ACTUAL),
            ("Frontera", COLOR_FRONTERA),
            ("Explorado", COLOR_EXPLORADO),
        ]
    if nodos_ruta:
        entradas.append(("Ruta", COLOR_RUTA))
    return entradas


def dibujar_grafo(
    problema: ProblemaGrafo,
    resultado: ResultadoBusqueda | None = None,
    inicio: str | None = None,
    objetivo: str | None = None,
    paso: int | None = None,
) -> Figure:
    """Figura del grafo con la ruta en rojo y, si hay ``resultado``, el orden de expansión.

    - Cada nodo se etiqueta ``"{nodo}\\nvisita={n}"`` si fue expandido (n = posición en
      ``orden_expansion`` más uno) y, si hay heurística hacia ``objetivo``, ``h=valor``.
    - Las aristas muestran su costo si el problema es ponderado, y flechas si es dirigido.
    - El inicio y el objetivo (los argumentos o, si faltan, los del problema) van de color
      propio; la ruta, en rojo (nodos y aristas).
    - Con más de 150 nodos se omiten las etiquetas, ``visita``, ``h``, costos y flechas; con
      más de 300 aristas, solo costos y flechas. La ruta en rojo se conserva siempre.
    - Con ``paso`` (un entero; fuera de rango se ajusta) se dibuja el estado después de esa
      iteración: el nodo actual de ``COLOR_ACTUAL``, la frontera amarilla, lo ya expandido
      verde y el resto gris. Sin ruta en rojo y con los números de visita solo hasta ese
      paso. Sin ``resultado``, sin pasos o con un ``paso`` que no es entero se dibuja como
      si no se hubiera pedido.

    Una ruta vacía, ``resultado=None`` o un inicio/objetivo que no está en el grafo no
    lanzan excepciones. La figura se crea sin pyplot y no hay que cerrarla.
    """
    nodos = _nodos(problema)
    if not nodos:
        fig, ax = nueva_figura(ANCHO_FIGURA, ALTO_FIGURA)
        ax.set_axis_off()
        ax.set_title(texto_seguro("Grafo vacío"), fontsize=10)
        return fig

    inicio = problema.inicio if inicio is None else inicio
    objetivo = problema.objetivo if objetivo is None else objetivo
    grafo = _construir(problema, nodos)
    layout, mayor_capa = _layout(problema, grafo, nodos, inicio)
    alto = _alto_de_figura(mayor_capa)
    fig, ax = nueva_figura(ANCHO_FIGURA, alto)
    ax.set_axis_off()

    grande = len(nodos) > MAX_NODOS_DETALLE
    denso = grafo.number_of_edges() > MAX_ARISTAS_DETALLE
    con_detalle_de_aristas = not grande and not denso
    situacion = situacion_del_paso(resultado, paso)
    nodos_ruta, aristas_ruta = (
        _ruta_en_el_grafo(resultado, grafo) if situacion is None else (set(), [])
    )
    etiquetas = {}
    if not grande:
        heuristica = problema.heuristica
        mostrar_h = heuristica is not None and (objetivo is None or objetivo == heuristica.objetivo)
        visitas = _numeros_de_visita(resultado, None if situacion is None else situacion.indice + 1)
        etiquetas = _etiquetas(problema, nodos, visitas, mostrar_h)
    lineas = max((etiqueta.count("\n") + 1 for etiqueta in etiquetas.values()), default=1)
    tam_nodo, tam_letra = _dimensiones(len(nodos), mayor_capa, alto, lineas)

    # Una sola colección de nodos: un color por nodo, en el orden de ``adyacencia``.
    rellenos, bordes, grosores = _estilo_de_nodos(nodos, inicio, objetivo, nodos_ruta, situacion)
    nx.draw_networkx_nodes(
        grafo, layout, nodelist=nodos, node_color=rellenos, edgecolors=bordes,
        linewidths=grosores, node_size=tam_nodo, ax=ax,
    )
    _dibujar_aristas(
        grafo, layout, ax, aristas_ruta, tam_nodo,
        con_flechas=con_detalle_de_aristas and problema.dirigido,
    )

    aviso = None
    if grande:
        aviso = f"{len(nodos)} nodos: se omiten etiquetas, costos y h"
    else:
        nx.draw_networkx_labels(
            grafo, layout, font_size=tam_letra, ax=ax,
            labels={nodo: texto_seguro(etiqueta) for nodo, etiqueta in etiquetas.items()},
        )
        if denso and (problema.dirigido or problema.ponderado):
            aviso = f"{grafo.number_of_edges()} aristas: se omiten flechas y costos"
    if situacion is None:
        titular(ax, resultado, aviso)
    else:  # "Sin camino" solo al llegar al final: antes sería adelantar el resultado
        titular(ax, resultado if situacion.es_la_ultima else None, aviso_del_paso(situacion, aviso))

    ax.margins(MARGEN_EJES)
    agregar_leyenda(fig, _entradas_de_leyenda(grafo, inicio, objetivo, nodos_ruta, situacion))
    if problema.ponderado and con_detalle_de_aristas:  # al final: ya no cambia transData
        _dibujar_costos(grafo, layout, ax, tam_letra, tam_nodo)
    return fig
