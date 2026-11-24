"""Gráfica de desempeño de la comparativa: tres paneles de barras, uno por métrica.

Los paneles son el costo de la ruta, las expansiones y el tiempo, con una barra por
algoritmo del mismo color en los tres. Lo que no existe no se dibuja y se dice con un texto:
un algoritmo sin ruta no tiene barra de costo (``sin ruta``) y uno sin tiempo medido no
tiene barra de tiempo (``sin medir``); así una barra ausente no se confunde con un cero.

La figura se crea sin pyplot (como las demás): Streamlit vuelve a ejecutar el script en cada
interacción y pyplot iría acumulando figuras abiertas.
"""
import math

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from integradora.busqueda.resultado import formatear_numero
from integradora.visual.estilo import (
    COLOR_ALGORITMO_DESCONOCIDO,
    COLOR_BORDE,
    COLORES_ALGORITMO,
    nueva_figura,
    texto_seguro,
)

# Columna de la tabla de la comparativa -> lo que se escribe donde no hay valor.
_PANELES = {"Costo": "sin ruta", "Expansiones": "sin ruta", "Tiempo (ms)": "sin medir"}
SIN_RESULTADOS = "No hay resultados que dibujar."

_ALTO = 3.4
_ANCHO_MINIMO, _ANCHO_MAXIMO = 8.0, 14.0
_ANCHO_POR_BARRA = 0.28
# Con más de este número de algoritmos las etiquetas del eje x se giran para no encimarse.
_MAX_ALGORITMOS_SIN_GIRAR = 6
_MARGEN_SUPERIOR = 1.18  # el eje llega un 18 % más arriba que la barra más alta (cabe su valor)


def dibujar_desempeno(tabla: pd.DataFrame) -> Figure:
    """Barras de costo, expansiones y tiempo por algoritmo, de la tabla de ``tabla_comparativa``.

    Lanza ``ValueError`` si a la tabla le faltan columnas. Con una tabla sin filas devuelve
    una figura que dice que no hay nada que dibujar.
    """
    faltan = [columna for columna in ("Algoritmo", *_PANELES) if columna not in tabla.columns]
    if faltan:
        raise ValueError(f"A la tabla le faltan las columnas: {', '.join(faltan)}.")
    if tabla.empty:
        return _figura_vacia()

    nombres = [str(nombre) for nombre in tabla["Algoritmo"]]
    colores = [COLORES_ALGORITMO.get(nombre, COLOR_ALGORITMO_DESCONOCIDO) for nombre in nombres]
    ancho = min(max(_ANCHO_MINIMO, _ANCHO_POR_BARRA * len(nombres) * len(_PANELES) + 2.0), _ANCHO_MAXIMO)
    fig = Figure(figsize=(ancho, _ALTO))
    ejes = fig.subplots(1, len(_PANELES))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.22, wspace=0.28)
    for eje, (columna, aviso) in zip(ejes, _PANELES.items()):
        valores = pd.to_numeric(tabla[columna], errors="coerce").tolist()
        _dibujar_panel(eje, columna, aviso, nombres, colores, valores)
    return fig


def _figura_vacia() -> Figure:
    fig, eje = nueva_figura(6.0, 1.6)
    eje.axis("off")
    eje.text(0.5, 0.5, texto_seguro(SIN_RESULTADOS), ha="center", va="center", fontsize=11)
    return fig


def _dibujar_panel(
    eje: Axes,
    titulo: str,
    aviso: str,
    nombres: list[str],
    colores: list[str],
    valores: list[float],
) -> None:
    """Una barra por valor que existe; donde falta, el ``aviso`` sobre la línea base."""
    posiciones = range(len(nombres))
    existentes = [i for i in posiciones if math.isfinite(valores[i])]
    if existentes:
        eje.bar(
            existentes,
            [valores[i] for i in existentes],
            color=[colores[i] for i in existentes],
            edgecolor=COLOR_BORDE,
            linewidth=0.6,
            width=0.7,
        )
    for i in posiciones:
        texto, altura = (
            (formatear_numero(valores[i]), valores[i]) if i in existentes else (aviso, 0.0)
        )
        eje.annotate(
            texto_seguro(texto),
            (i, altura),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="black" if i in existentes else "#666666",
        )
    maximo = max((valores[i] for i in existentes), default=0.0)
    eje.set_ylim(0, maximo * _MARGEN_SUPERIOR if maximo > 0 else 1.0)
    eje.set_xlim(-0.6, len(nombres) - 0.4)
    eje.set_title(texto_seguro(titulo), fontsize=10)
    eje.set_xticks(list(posiciones))
    girar = len(nombres) > _MAX_ALGORITMOS_SIN_GIRAR
    eje.set_xticklabels(
        [texto_seguro(nombre) for nombre in nombres],
        rotation=45 if girar else 0,
        ha="right" if girar else "center",
        fontsize=8,
    )
    eje.spines[["top", "right"]].set_visible(False)
