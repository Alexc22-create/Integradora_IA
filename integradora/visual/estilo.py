"""Colores, umbrales y piezas comunes de los dibujos de grafos y laberintos.

Las figuras se crean con ``Figure`` directamente, sin pyplot: Streamlit vuelve a
ejecutar el script en cada interacción y pyplot iría acumulando figuras abiertas.
"""
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

# Nodos y celdas. El inicio (azul) y el objetivo (naranja) se distinguen entre sí y de
# la ruta (rojo) también para quien confunde el rojo con el verde.
COLOR_NODO = "#e0e0e0"
COLOR_INICIO = "#5b9bd5"
COLOR_OBJETIVO = "#ff9f1c"
COLOR_RUTA = "red"
COLOR_BORDE = "#555555"

# Paso a paso: el nodo (o celda) que se expande en esa iteración, la frontera y lo ya
# expandido. El actual es morado a propósito: el naranja se parecería al del objetivo.
COLOR_ACTUAL = "#8e44ad"
COLOR_FRONTERA = "#f7dc6f"
COLOR_EXPLORADO = "#82e0aa"
COLOR_ARISTA = "#9a9a9a"

# Un color por algoritmo de búsqueda (paleta de Okabe e Ito, distinguible con daltonismo),
# el mismo en todas las gráficas de la comparativa; los que no están aquí van en gris.
COLORES_ALGORITMO = {
    "BFS": "#0072B2",
    "DFS": "#E69F00",
    "UCS": "#009E73",
    "Greedy": "#CC79A7",
    "A*": "#D55E00",
}
COLOR_ALGORITMO_DESCONOCIDO = "#999999"

# Gráficas del algoritmo genético (misma paleta de Okabe e Ito): el mejor individuo en
# bermellón, el promedio en azul, la población final en blanco con borde y el paisaje en gris.
COLOR_MEJOR = "#D55E00"
COLOR_PROMEDIO = "#0072B2"
COLOR_PAISAJE = "#b8c4d6"

# Laberinto.
COLOR_LIBRE = "white"
COLOR_PARED = "#2b2b2b"
COLOR_VISITADO = "#cfe3f7"
COLOR_CUADRICULA = "#d0d0d0"

# Con más de MAX_NODOS_DETALLE nodos (o MAX_ARISTAS_DETALLE aristas) un grafo es
# ilegible y lento de dibujar: se omiten etiquetas, costos, h y flechas, pero la ruta
# se sigue marcando en rojo. Lo mismo pasa con los números de orden de un laberinto
# de más de MAX_CELDAS_NUMEROS celdas.
MAX_NODOS_DETALLE = 150
MAX_ARISTAS_DETALLE = 300
MAX_CELDAS_NUMEROS = 400

# Márgenes de la figura (fracciones de su alto): el eje va entre ``_BORDE_INFERIOR`` y
# ``_BORDE_SUPERIOR``; si hay leyenda, el borde inferior sube a ``_BORDE_CON_LEYENDA``.
_BORDE_SUPERIOR = 0.93
_BORDE_INFERIOR = 0.03
_BORDE_CON_LEYENDA = 0.10

# Fracción del alto de la figura que ocupa el eje en el caso más ajustado (con leyenda).
FRACCION_ALTO_EJE = _BORDE_SUPERIOR - _BORDE_CON_LEYENDA


def texto_seguro(texto: object) -> str:
    """``texto`` listo para ponerlo en matplotlib tal como está escrito.

    Matplotlib interpreta como matemática (mathtext) lo que va entre dos ``$``: ``a$b$c``
    sale con la ``b`` en cursiva y ``$\\foo$`` lanza ``ValueError`` al guardar la figura.
    Aquí cada ``$`` se escapa como ``\\$``, que matplotlib dibuja como un ``$`` literal.

    Hay que aplicarla UNA vez, en el último momento, a todo texto que pueda traer datos
    del usuario (nombres de nodos, costos, valores de ``h``) o que interpole alguno; el
    resto de los caracteres especiales (``_``, ``^``, ``{``, ``%``...) solo importan dentro
    de ``$...$`` y quedan inofensivos. Aplicada dos veces dejaría una barra visible de más.
    """
    return str(texto).replace("$", "\\$")


SIN_CAMINO = "Sin camino"


def titular(ax: Axes, resultado: object | None, aviso: str | None = None) -> None:
    """Título del eje: ``Sin camino`` (en rojo) si la búsqueda no encontró ruta, y el ``aviso``.

    Es lo que pide el manual (§8.3) cuando no hay ruta. Con ``resultado=None`` (aún no se
    buscó) o con una ruta encontrada solo queda el ``aviso``, si lo hay. ``resultado`` es un
    ``ResultadoBusqueda``; se tipa como ``object`` para no importar el módulo de búsqueda.
    """
    sin_camino = resultado is not None and not getattr(resultado, "encontrada", True)
    partes = ([SIN_CAMINO] if sin_camino else []) + ([aviso] if aviso else [])
    if not partes:
        return
    ax.set_title(
        texto_seguro(" · ".join(partes)),
        fontsize=10 if sin_camino else 9,
        color=COLOR_RUTA if sin_camino else "black",
        fontweight="bold" if sin_camino else "normal",
    )


def nueva_figura(ancho: float, alto: float) -> tuple[Figure, Axes]:
    """Figura vacía con un solo eje de dibujo (``fig.axes[0]``) y márgenes mínimos."""
    fig = Figure(figsize=(ancho, alto))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(
        left=0.02, right=0.98, top=_BORDE_SUPERIOR, bottom=_BORDE_INFERIOR
    )
    return fig, ax


def agregar_leyenda(fig: Figure, entradas: list[tuple[str, str]]) -> None:
    """Leyenda de ``(texto, color)`` bajo el dibujo; no añade nada al eje."""
    if not entradas:
        return
    muestras = [
        Patch(facecolor=color, edgecolor=COLOR_BORDE, label=texto_seguro(texto))
        for texto, color in entradas
    ]
    fig.legend(
        handles=muestras, loc="lower center", ncol=len(muestras), frameon=False, fontsize=9
    )
    fig.subplots_adjust(bottom=_BORDE_CON_LEYENDA)
