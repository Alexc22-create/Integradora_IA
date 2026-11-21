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
COLOR_ARISTA = "#9a9a9a"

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


def nueva_figura(ancho: float, alto: float) -> tuple[Figure, Axes]:
    """Figura vacía con un solo eje de dibujo (``fig.axes[0]``) y márgenes mínimos."""
    fig = Figure(figsize=(ancho, alto))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.03)
    return fig, ax


def agregar_leyenda(fig: Figure, entradas: list[tuple[str, str]]) -> None:
    """Leyenda de ``(texto, color)`` bajo el dibujo; no añade nada al eje."""
    if not entradas:
        return
    muestras = [
        Patch(facecolor=color, edgecolor=COLOR_BORDE, label=texto) for texto, color in entradas
    ]
    fig.legend(
        handles=muestras, loc="lower center", ncol=len(muestras), frameon=False, fontsize=9
    )
    fig.subplots_adjust(bottom=0.1)
