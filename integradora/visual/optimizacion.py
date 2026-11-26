"""Gráficas del algoritmo genético: su convergencia, la función que optimiza y varias corridas.

``dibujar_convergencia`` muestra el mejor valor y el promedio de cada generación.
``dibujar_corridas`` muestra el mejor valor de cada corrida de ``comparar_corridas``.
Para el Hill Climbing: ``dibujar_convergencia_hc`` (valor por paso), ``dibujar_trayectoria_hc``
(los estados que recorrió sobre la función) y ``dibujar_comparacion_algoritmos`` (cada corrida
contra la del genético con la misma semilla).
``dibujar_funcion`` dibuja la función objetivo con la población final y el mejor individuo
encima: una curva si tiene una variable, un mapa de colores con curvas de nivel si tiene dos
y nada (``None``) con cero o con tres o más, que no se pueden ver en un plano. En un paisaje
discreto (manual §4.5) cada estado es una barra (una línea si son más de ``MAX_BARRAS``).

Dónde la función no se puede evaluar (``log(x)`` con ``x <= 0``, una división entre cero) el
valor es ``nan`` y matplotlib deja un hueco: el dibujo nunca lanza por el dominio. Si no se
puede evaluar en ningún punto, la figura lo dice con un texto.

Las figuras se crean con ``Figure`` y no con pyplot (Streamlit vuelve a ejecutar el script en
cada interacción y pyplot iría acumulando figuras abiertas). Todo texto que pueda traer datos
del archivo (los nombres de las variables) pasa por ``texto_seguro``.
"""
import math
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from integradora.datos.modelos import ProblemaOptimizacion, ProblemaPaisaje, Variable
from integradora.optimizacion.expresiones import compilar_funcion
from integradora.optimizacion.genetico import ResultadoGenetico
from integradora.optimizacion.hill_climbing import INICIO, REINICIO, ResultadoHC
from integradora.visual.estilo import (
    COLOR_BORDE,
    COLOR_MEJOR,
    COLOR_PAISAJE,
    COLOR_PROMEDIO,
    nueva_figura,
    texto_seguro,
)

PUNTOS_POR_EJE = 60  # la malla de la curva y del mapa: 60 puntos por variable
MAX_BARRAS = 80  # con más estados un paisaje se dibuja como línea
MAX_ETIQUETAS_CORRIDAS = 20  # semillas rotuladas en el eje de las corridas
ETIQUETA_MAXIMA = 24  # los nombres de variable más largos se recortan en los ejes
SIN_EVALUAR = "Ningún individuo se pudo evaluar: la función falla en todo el dominio."
SIN_DOMINIO = "La función no se puede evaluar en ningún punto del dominio de las variables."

_ANCHO, _ALTO = 7.5, 4.2
_OBJETIVO = {"max": "máximo", "min": "mínimo"}
# El contrato de las expresiones compiladas (ver ``optimizacion.expresiones``).
_ERRORES_DE_EVALUACION = (OverflowError, ZeroDivisionError, ValueError)
_ETIQUETA_POBLACION = "Población final"
_ETIQUETA_MEJOR = "Mejor"

Funcion = Callable[[Mapping[str, float]], float]


def dibujar_convergencia(resultado: ResultadoGenetico) -> Figure:
    """El mejor valor y el promedio de la población en cada generación (la 0 es la inicial).

    Si ninguna generación tuvo un individuo evaluable, devuelve una figura que lo dice.
    """
    generaciones = [fila.generacion for fila in resultado.generaciones]
    mejor = [fila.mejor_fitness for fila in resultado.generaciones]
    promedio = [fila.fitness_medio for fila in resultado.generaciones]
    if not any(math.isfinite(valor) for valor in (*mejor, *promedio)):
        return _figura_con_aviso(SIN_EVALUAR)
    fig, eje = _figura_con_ejes()
    eje.plot(generaciones, mejor, color=COLOR_MEJOR, linewidth=2.2, label="Mejor")
    eje.plot(generaciones, promedio, color=COLOR_PROMEDIO, linewidth=1.6, linestyle="--", label="Promedio")
    eje.set_xlabel(texto_seguro("Generación"))
    eje.set_ylabel(texto_seguro("Valor de la función"))
    eje.set_title(texto_seguro("Convergencia del algoritmo genético"), fontsize=11)
    eje.grid(True, alpha=0.3)
    eje.legend(loc="best", fontsize=9)
    return fig


def dibujar_funcion(
    problema: ProblemaOptimizacion | ProblemaPaisaje, resultado: ResultadoGenetico
) -> Figure | None:
    """La función objetivo con la población final y el mejor individuo del ``resultado``.

    ``resultado`` tiene que venir de ``ejecutar_genetico`` sobre este mismo ``problema``.
    Devuelve ``None`` si el problema no tiene una o dos variables.
    """
    if isinstance(problema, ProblemaPaisaje):
        return _figura_de_paisaje(problema, resultado)
    nombres = list(problema.variables)
    if len(nombres) not in (1, 2):
        return None
    funcion = compilar_funcion(problema.funcion, nombres)
    if len(nombres) == 1:
        return _figura_de_una_variable(problema, resultado, funcion)
    return _figura_de_dos_variables(problema, resultado, funcion)


def dibujar_corridas(tabla: pd.DataFrame, resumen: Mapping[str, float]) -> Figure:
    """El mejor valor de cada corrida (una barra por semilla) y su media.

    ``tabla`` y ``resumen`` son lo que devuelve ``comparar_corridas``. Una corrida sin valor
    no tiene barra; si ninguna lo tiene, la figura lo dice. Con más de ``MAX_ETIQUETAS_CORRIDAS``
    corridas solo se rotulan algunas semillas, para que no se encimen.
    """
    valores = [float(valor) for valor in tabla["Mejor fitness"]]
    if not any(math.isfinite(valor) for valor in valores):
        return _figura_con_aviso(SIN_EVALUAR)
    semillas = [str(semilla) for semilla in tabla["Semilla"]]
    posiciones = list(range(len(valores)))
    fig, eje = _figura_con_ejes()
    visibles = [(x, valor) for x, valor in zip(posiciones, valores) if math.isfinite(valor)]
    eje.bar(
        [x for x, _ in visibles], [valor for _, valor in visibles],
        color=COLOR_PROMEDIO, edgecolor=COLOR_BORDE, linewidth=0.6, label="Mejor valor de la corrida",
    )
    media = resumen.get("media", math.nan)
    if math.isfinite(media):
        eje.plot(
            [-0.5, len(valores) - 0.5], [media, media], color=COLOR_MEJOR, linewidth=2.0,
            linestyle="--", label=texto_seguro(f"Media ({media:g})"),
        )
    salto = max(1, math.ceil(len(valores) / MAX_ETIQUETAS_CORRIDAS))
    eje.set_xticks(posiciones[::salto], semillas[::salto])
    eje.set_xlim(-0.5, len(valores) - 0.5)
    eje.set_xlabel(texto_seguro("Semilla"))
    eje.set_ylabel(texto_seguro("Valor de la función"))
    eje.set_title(texto_seguro("Mejor valor en cada corrida"), fontsize=11)
    eje.grid(True, axis="y", alpha=0.3)
    eje.legend(loc="best", fontsize=9)
    return fig


# ---------------------------------------------------------------------------
# Hill Climbing: convergencia, trayectoria y comparación con el genético
# ---------------------------------------------------------------------------

MAX_PUNTOS_TRAYECTORIA = 400  # con más pasos la trayectoria se dibuja con una muestra
_ETIQUETA_TRAYECTORIA = "Trayectoria"
_ETIQUETA_INICIO = "Inicio de un intento"


def dibujar_convergencia_hc(resultado: ResultadoHC) -> Figure:
    """El valor del estado actual y el mejor valor de todos los intentos, paso a paso.

    Una línea punteada vertical marca cada reinicio. Si ningún paso tuvo un valor evaluable,
    devuelve una figura que lo dice.
    """
    pasos = [fila.paso for fila in resultado.pasos]
    mejor = [fila.mejor_valor for fila in resultado.pasos]
    actual = [fila.valor for fila in resultado.pasos]
    if not any(math.isfinite(valor) for valor in (*mejor, *actual)):
        return _figura_con_aviso("Ningún estado se pudo evaluar: la función falla en todo el dominio.")
    fig, eje = _figura_con_ejes()
    eje.plot(pasos, actual, color=COLOR_PROMEDIO, linewidth=1.4, linestyle="--", label="Estado actual")
    eje.plot(pasos, mejor, color=COLOR_MEJOR, linewidth=2.2, label="Mejor valor")
    reinicios = [fila.paso for fila in resultado.pasos if fila.tipo == REINICIO]
    for i, paso in enumerate(reinicios):
        eje.axvline(paso, color=COLOR_BORDE, linewidth=0.8, linestyle=":", alpha=0.7,
                    label="Reinicio" if i == 0 else None)
    eje.set_xlabel(texto_seguro("Paso"))
    eje.set_ylabel(texto_seguro("Valor de la función"))
    eje.set_title(texto_seguro("Convergencia del Hill Climbing"), fontsize=11)
    eje.grid(True, alpha=0.3)
    eje.legend(loc="best", fontsize=9)
    return fig


def _segmentos(resultado: ResultadoHC) -> list[list[dict[str, float]]]:
    """Los estados que visitó cada intento, en orden (un segmento por intento)."""
    segmentos: list[list[dict[str, float]]] = []
    for fila in resultado.pasos:
        if fila.tipo in (INICIO, REINICIO) or not segmentos:
            segmentos.append([fila.estado])
        elif fila.movimiento is not None:
            segmentos[-1].append(fila.movimiento)
    total = sum(len(segmento) for segmento in segmentos)
    if total > MAX_PUNTOS_TRAYECTORIA:  # una muestra uniforme que conserva el primero y el último
        salto = math.ceil(total / MAX_PUNTOS_TRAYECTORIA)
        segmentos = [
            [*segmento[:-1:salto], segmento[-1]] if len(segmento) > 1 else segmento
            for segmento in segmentos
        ]
    return segmentos


def dibujar_trayectoria_hc(
    problema: ProblemaOptimizacion | ProblemaPaisaje, resultado: ResultadoHC
) -> Figure | None:
    """La función objetivo con los estados que recorrió el Hill Climbing y el mejor.

    ``resultado`` tiene que venir de ``ejecutar_hill_climbing`` sobre este mismo ``problema``.
    Devuelve ``None`` si la función no tiene una o dos variables.
    """
    segmentos = _segmentos(resultado)
    if isinstance(problema, ProblemaPaisaje):
        return _trayectoria_de_paisaje(problema, resultado, segmentos)
    nombres = list(problema.variables)
    if len(nombres) not in (1, 2):
        return None
    funcion = compilar_funcion(problema.funcion, nombres)
    if len(nombres) == 1:
        return _trayectoria_de_una_variable(problema, resultado, segmentos, funcion)
    return _trayectoria_de_dos_variables(problema, resultado, segmentos, funcion)


def _marcar_trayectoria(
    eje: Axes,
    segmentos: list[list[tuple[float, float]]],
    mejor: tuple[float, float],
    *,
    con_borde: bool = False,
) -> None:
    """Cada intento como una línea con sus estados; el inicio, hueco; el mejor, una estrella."""
    color = "white" if con_borde else COLOR_PROMEDIO
    for i, segmento in enumerate(segmentos):
        puntos = [(x, y) for x, y in segmento if math.isfinite(x) and math.isfinite(y)]
        if not puntos:
            continue
        xs, ys = zip(*puntos)
        eje.plot(xs, ys, color=color, linewidth=1.2, alpha=0.8, marker="o", markersize=3.5,
                 zorder=4, label=_ETIQUETA_TRAYECTORIA if i == 0 else None)
        eje.scatter([xs[0]], [ys[0]], s=45, facecolor="none", edgecolor="black", linewidth=1.0,
                    zorder=5, label=_ETIQUETA_INICIO if i == 0 else None)
    if all(math.isfinite(valor) for valor in mejor):
        eje.scatter([mejor[0]], [mejor[1]], s=170, marker="*", facecolor=COLOR_MEJOR,
                    edgecolor="black", linewidth=0.8, zorder=6, label=_ETIQUETA_MEJOR)


def _trayectoria_de_paisaje(
    problema: ProblemaPaisaje, resultado: ResultadoHC, segmentos: list[list[dict[str, float]]]
) -> Figure:
    estados, valores = problema.estados, problema.valores
    fig, eje = _figura_con_ejes()
    if len(valores) <= MAX_BARRAS:
        eje.bar(estados, valores, width=0.8 * problema.paso, color=COLOR_PAISAJE, edgecolor=COLOR_BORDE, linewidth=0.5)
    else:
        eje.plot(estados, valores, color=COLOR_PROMEDIO, linewidth=1.4)
    puntos = [[(e["x"], valores[_indice(problema, e["x"])]) for e in segmento] for segmento in segmentos]
    mejor_x = resultado.mejor_estado["x"]
    _marcar_trayectoria(eje, puntos, (mejor_x, resultado.mejor_valor))
    eje.set_xlabel(texto_seguro("x"))
    eje.set_ylabel(texto_seguro("Valor de la función"))
    eje.set_title(texto_seguro(f"Paisaje discreto: se busca el {_OBJETIVO[problema.objetivo]}"), fontsize=11)
    eje.grid(True, axis="y", alpha=0.3)
    eje.legend(loc="best", fontsize=8)
    return fig


def _trayectoria_de_una_variable(
    problema: ProblemaOptimizacion, resultado: ResultadoHC,
    segmentos: list[list[dict[str, float]]], funcion: Funcion,
) -> Figure:
    (nombre, variable), = problema.variables.items()
    bajo, alto = _limites(variable)
    xs = np.linspace(bajo, alto, PUNTOS_POR_EJE)
    ys = np.array([_evaluar(funcion, {nombre: float(x)}) for x in xs])
    if not np.isfinite(ys).any():
        return _figura_con_aviso(SIN_DOMINIO)
    fig, eje = _figura_con_ejes()
    eje.plot(xs, ys, color=COLOR_PROMEDIO, linewidth=1.8, label="f")
    puntos = [[(e[nombre], _evaluar(funcion, e)) for e in segmento] for segmento in segmentos]
    _marcar_trayectoria(eje, puntos, (resultado.mejor_estado[nombre], resultado.mejor_valor))
    _ajustar_dominio(eje, bajo, alto)
    eje.set_xlabel(texto_seguro(_etiqueta(nombre)))
    eje.set_ylabel(texto_seguro(f"f({_etiqueta(nombre)})"))
    eje.set_title(texto_seguro(f"Función objetivo: se busca el {_OBJETIVO[problema.objetivo]}"), fontsize=11)
    eje.grid(True, alpha=0.3)
    eje.legend(loc="best", fontsize=8)
    return fig


def _trayectoria_de_dos_variables(
    problema: ProblemaOptimizacion, resultado: ResultadoHC,
    segmentos: list[list[dict[str, float]]], funcion: Funcion,
) -> Figure:
    (nx, vx), (ny, vy) = problema.variables.items()
    (x0, x1), (y0, y1) = _limites(vx), _limites(vy)
    xs, ys = np.linspace(x0, x1, PUNTOS_POR_EJE), np.linspace(y0, y1, PUNTOS_POR_EJE)
    z = np.array([[_evaluar(funcion, {nx: float(x), ny: float(y)}) for x in xs] for y in ys])
    if not np.isfinite(z).any():
        return _figura_con_aviso(SIN_DOMINIO)
    fig, eje = _figura_con_ejes(derecha=0.9)
    z = np.ma.masked_invalid(z)
    malla = eje.pcolormesh(xs, ys, z, shading="auto", cmap="viridis")
    if _tiene_relieve(z):
        eje.contour(xs, ys, z, levels=10, colors="white", linewidths=0.5, alpha=0.6)
    barra = fig.colorbar(malla, ax=eje)
    barra.set_label(texto_seguro(f"f({_etiqueta(nx)}, {_etiqueta(ny)})"))
    puntos = [[(e[nx], e[ny]) for e in segmento] for segmento in segmentos]
    mejor = resultado.mejor_estado
    _marcar_trayectoria(eje, puntos, (mejor[nx], mejor[ny]), con_borde=True)
    _ajustar_dominio(eje, x0, x1)
    _ajustar_dominio(eje, y0, y1, vertical=True)
    eje.set_xlabel(texto_seguro(_etiqueta(nx)))
    eje.set_ylabel(texto_seguro(_etiqueta(ny)))
    eje.set_title(texto_seguro(f"Función objetivo: se busca el {_OBJETIVO[problema.objetivo]}"), fontsize=11)
    eje.legend(loc="upper right", fontsize=8, framealpha=0.85)
    return fig


def dibujar_comparacion_algoritmos(tabla_hc: pd.DataFrame, tabla_ga: pd.DataFrame) -> Figure:
    """El mejor valor de cada corrida de los dos algoritmos, una pareja de barras por semilla.

    ``tabla_hc`` y ``tabla_ga`` son las de ``comparar_corridas_hc`` y ``comparar_corridas``;
    se emparejan por semilla. Una corrida sin valor no tiene barra; si ninguna lo tiene, la
    figura lo dice.
    """
    hc = {int(s): float(v) for s, v in zip(tabla_hc["Semilla"], tabla_hc["Mejor valor"])}
    ga = {int(s): float(v) for s, v in zip(tabla_ga["Semilla"], tabla_ga["Mejor fitness"])}
    semillas = sorted(set(hc) | set(ga))
    if not any(math.isfinite(v) for v in (*hc.values(), *ga.values())):
        return _figura_con_aviso(SIN_EVALUAR)
    fig, eje = _figura_con_ejes()
    ancho = 0.4
    for desplazamiento, datos, color, etiqueta in (
        (-ancho / 2, hc, COLOR_PROMEDIO, "Hill Climbing"),
        (ancho / 2, ga, COLOR_MEJOR, "Genético"),
    ):
        visibles = [(i + desplazamiento, datos[s]) for i, s in enumerate(semillas)
                    if s in datos and math.isfinite(datos[s])]
        if visibles:
            eje.bar([x for x, _ in visibles], [v for _, v in visibles], width=ancho, color=color,
                    edgecolor=COLOR_BORDE, linewidth=0.6, label=etiqueta)
    salto = max(1, math.ceil(len(semillas) / MAX_ETIQUETAS_CORRIDAS))
    posiciones = list(range(len(semillas)))
    eje.set_xticks(posiciones[::salto], [str(s) for s in semillas][::salto])
    eje.set_xlim(-0.7, len(semillas) - 0.3)
    eje.set_xlabel(texto_seguro("Semilla"))
    eje.set_ylabel(texto_seguro("Valor de la función"))
    eje.set_title(texto_seguro("Mejor valor de cada corrida: Hill Climbing contra genético"), fontsize=11)
    eje.grid(True, axis="y", alpha=0.3)
    eje.legend(loc="best", fontsize=9)
    return fig


# ---------------------------------------------------------------------------
# Una variable
# ---------------------------------------------------------------------------


def _figura_de_una_variable(
    problema: ProblemaOptimizacion, resultado: ResultadoGenetico, funcion: Funcion
) -> Figure:
    (nombre, variable), = problema.variables.items()
    bajo, alto = _limites(variable)
    xs = np.linspace(bajo, alto, PUNTOS_POR_EJE)
    ys = np.array([_evaluar(funcion, {nombre: float(x)}) for x in xs])
    if not np.isfinite(ys).any():
        return _figura_con_aviso(SIN_DOMINIO)
    fig, eje = _figura_con_ejes()
    eje.plot(xs, ys, color=COLOR_PROMEDIO, linewidth=1.8, label="f")
    puntos = [
        (individuo[nombre], _evaluar(funcion, individuo)) for individuo in resultado.poblacion_final
    ]
    _marcar_poblacion_y_mejor(eje, puntos, (resultado.mejor_individuo[nombre], resultado.mejor_fitness))
    _ajustar_dominio(eje, bajo, alto)
    eje.set_xlabel(texto_seguro(_etiqueta(nombre)))
    eje.set_ylabel(texto_seguro(f"f({_etiqueta(nombre)})"))
    eje.set_title(texto_seguro(f"Función objetivo: se busca el {_OBJETIVO[problema.objetivo]}"), fontsize=11)
    eje.grid(True, alpha=0.3)
    eje.legend(loc="best", fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# Dos variables
# ---------------------------------------------------------------------------


def _figura_de_dos_variables(
    problema: ProblemaOptimizacion, resultado: ResultadoGenetico, funcion: Funcion
) -> Figure:
    (nx, vx), (ny, vy) = problema.variables.items()
    (x0, x1), (y0, y1) = _limites(vx), _limites(vy)
    xs, ys = np.linspace(x0, x1, PUNTOS_POR_EJE), np.linspace(y0, y1, PUNTOS_POR_EJE)
    z = np.array([[_evaluar(funcion, {nx: float(x), ny: float(y)}) for x in xs] for y in ys])
    if not np.isfinite(z).any():
        return _figura_con_aviso(SIN_DOMINIO)
    fig, eje = _figura_con_ejes(derecha=0.9)
    z = np.ma.masked_invalid(z)
    malla = eje.pcolormesh(xs, ys, z, shading="auto", cmap="viridis")
    if _tiene_relieve(z):
        eje.contour(xs, ys, z, levels=10, colors="white", linewidths=0.5, alpha=0.6)
    barra = fig.colorbar(malla, ax=eje)
    barra.set_label(texto_seguro(f"f({_etiqueta(nx)}, {_etiqueta(ny)})"))

    poblacion = [
        (individuo[nx], individuo[ny]) for individuo in resultado.poblacion_final
    ]
    mejor = resultado.mejor_individuo
    _marcar_poblacion_y_mejor(eje, poblacion, (mejor[nx], mejor[ny]), con_borde=True)
    _ajustar_dominio(eje, x0, x1)
    _ajustar_dominio(eje, y0, y1, vertical=True)
    eje.set_xlabel(texto_seguro(_etiqueta(nx)))
    eje.set_ylabel(texto_seguro(_etiqueta(ny)))
    eje.set_title(texto_seguro(f"Función objetivo: se busca el {_OBJETIVO[problema.objetivo]}"), fontsize=11)
    eje.legend(loc="upper right", fontsize=8, framealpha=0.85)
    return fig


def _tiene_relieve(z: np.ma.MaskedArray) -> bool:
    """Hay curvas de nivel que dibujar: la función no es (casi) constante ni desborda."""
    minimo, maximo = float(z.min()), float(z.max())
    rango = maximo - minimo
    return math.isfinite(rango) and rango > 1e-9 * max(1.0, abs(minimo), abs(maximo))


# ---------------------------------------------------------------------------
# Paisaje discreto
# ---------------------------------------------------------------------------


def _figura_de_paisaje(problema: ProblemaPaisaje, resultado: ResultadoGenetico) -> Figure:
    estados, valores = problema.estados, problema.valores
    fig, eje = _figura_con_ejes()
    if len(valores) <= MAX_BARRAS:
        eje.bar(estados, valores, width=0.8 * problema.paso, color=COLOR_PAISAJE, edgecolor=COLOR_BORDE, linewidth=0.5)
    else:
        eje.plot(estados, valores, color=COLOR_PROMEDIO, linewidth=1.4)
    poblacion = [(individuo["x"], valores[_indice(problema, individuo["x"])]) for individuo in resultado.poblacion_final]
    _marcar_poblacion_y_mejor(eje, poblacion, (resultado.mejor_individuo["x"], resultado.mejor_fitness))
    eje.set_xlabel(texto_seguro("x"))
    eje.set_ylabel(texto_seguro("Valor de la función"))
    eje.set_title(texto_seguro(f"Paisaje discreto: se busca el {_OBJETIVO[problema.objetivo]}"), fontsize=11)
    eje.grid(True, axis="y", alpha=0.3)
    eje.legend(loc="best", fontsize=8)
    return fig


def _indice(problema: ProblemaPaisaje, x: float) -> int:
    """Posición del estado ``x`` (los individuos del genético siempre traen un ``x`` del dominio)."""
    return min(max(round((x - problema.dominio_min) / problema.paso), 0), problema.n - 1)


# ---------------------------------------------------------------------------
# Piezas comunes
# ---------------------------------------------------------------------------


def _limites(variable: Variable) -> tuple[float, float]:
    """Los límites que usa el genético: en una variable entera, los enteros que caben."""
    if variable.tipo == "entero":
        return float(math.ceil(variable.min)), float(math.floor(variable.max))
    return float(variable.min), float(variable.max)


def _evaluar(funcion: Funcion, entorno: Mapping[str, float]) -> float:
    """``f(entorno)`` o ``nan`` donde la función no existe."""
    try:
        return funcion(entorno)
    except _ERRORES_DE_EVALUACION:
        return math.nan


def _etiqueta(nombre: str) -> str:
    return nombre if len(nombre) <= ETIQUETA_MAXIMA else nombre[: ETIQUETA_MAXIMA - 1] + "…"


def _ajustar_dominio(eje: Axes, bajo: float, alto: float, *, vertical: bool = False) -> None:
    """Los límites del eje son el dominio de la variable; si es un solo valor, se deja aire."""
    if bajo == alto:
        bajo, alto = bajo - 0.5, alto + 0.5
    (eje.set_ylim if vertical else eje.set_xlim)(bajo, alto)


def _marcar_poblacion_y_mejor(
    eje: Axes,
    poblacion: list[tuple[float, float]],
    mejor: tuple[float, float],
    *,
    con_borde: bool = False,
) -> None:
    """La población final (sin los puntos que no se pudieron evaluar) y el mejor individuo."""
    evaluables = [(x, y) for x, y in poblacion if math.isfinite(x) and math.isfinite(y)]
    if evaluables:
        xs, ys = zip(*evaluables)
        eje.scatter(
            xs, ys, s=22, facecolor="white" if con_borde else COLOR_BORDE,
            edgecolor="black" if con_borde else "none", linewidth=0.6, alpha=0.85, zorder=4,
            label=_ETIQUETA_POBLACION,
        )
    if all(math.isfinite(valor) for valor in mejor):
        eje.scatter(
            [mejor[0]], [mejor[1]], s=170, marker="*", facecolor=COLOR_MEJOR,
            edgecolor="black", linewidth=0.8, zorder=5, label=_ETIQUETA_MEJOR,
        )


def _figura_con_ejes(derecha: float = 0.97) -> tuple[Figure, Axes]:
    fig = Figure(figsize=(_ANCHO, _ALTO))
    eje = fig.add_subplot(111)
    fig.subplots_adjust(left=0.11, right=derecha, top=0.90, bottom=0.15)
    return fig, eje


def _figura_con_aviso(texto: str) -> Figure:
    fig, eje = nueva_figura(6.0, 1.6)
    eje.axis("off")
    eje.text(0.5, 0.5, texto_seguro(texto), ha="center", va="center", fontsize=11, wrap=True)
    return fig
