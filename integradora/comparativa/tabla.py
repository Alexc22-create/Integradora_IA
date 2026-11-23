"""Ejecución de la comparativa (con medición de tiempos) y su tabla resumen (diseño §6.4 y §9).

``ejecutar_comparativa`` corre cada algoritmo elegido sobre el mismo problema. De cada
uno devuelve el resultado de una corrida que registra los pasos (la que sirve para las
tablas de iteraciones) con el tiempo medido aparte: la mediana de varias corridas sin
registro, para no medir el costo de armar la tabla de pasos.

``tabla_comparativa`` resume esos resultados en una fila por algoritmo.
"""
import dataclasses
import math
import statistics
import time
from typing import Callable

import pandas as pd

from integradora.busqueda import ALGORITMOS
from integradora.busqueda.espacio import EspacioBusqueda, Estado
from integradora.busqueda.resultado import ResultadoBusqueda, describir_estado, formatear_numero

# Corridas cronometradas por algoritmo, como mucho, y las que se hacen como mínimo aunque
# se pase del presupuesto de tiempo (la mediana de menos de tres corridas no dice mucho).
REPETICIONES_POR_DEFECTO = 20
MIN_CORRIDAS = 3

# Una ruta de más estados que ``MAX_ESTADOS_RUTA`` se abrevia: sus primeros y últimos
# ``ESTADOS_A_CADA_LADO`` estados y puntos suspensivos en medio.
MAX_ESTADOS_RUTA = 25
ESTADOS_A_CADA_LADO = 10
SEPARADOR_DE_RUTA = " → "
SIN_RUTA = "—"

COLUMNAS = [
    "Algoritmo",
    "¿Encontró ruta?",
    "Ruta",
    "Costo",
    "Pasos",
    "Expansiones",
    "Generados",
    "Tiempo (ms)",
]


def ejecutar_comparativa(
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    algoritmos: list[str],
    repeticiones: int = REPETICIONES_POR_DEFECTO,
    *,
    presupuesto_s: float = 2.0,
) -> list[ResultadoBusqueda]:
    """Ejecuta cada algoritmo de ``algoritmos`` de ``inicio`` a ``objetivo`` y mide su tiempo.

    Devuelve un resultado por algoritmo, en el orden de ``algoritmos`` y sin repetidos.
    Cada algoritmo corre primero una vez con ``registrar=True`` (esa corrida también lo
    calienta) y su resultado es el que se devuelve. Después corre hasta ``repeticiones``
    veces con ``registrar=False``, cronometradas con ``time.perf_counter``; la mediana de
    esas corridas es el ``tiempo_s`` del resultado (siempre mayor que cero).

    Si las corridas cronometradas de un algoritmo suman más de ``presupuesto_s`` segundos
    y ya se hicieron al menos tres, no se repite más. Entonces la mediana sale de menos de
    ``repeticiones`` corridas y el resultado lleva, al final de sus ``notas``, una nota que
    lo dice. Si se hacen todas las corridas (también si ``repeticiones`` es menor que 3)
    no hay nota.

    Lanza ``ValueError`` si ``repeticiones`` es menor que 1 o si algún nombre de
    ``algoritmos`` no está en ``ALGORITMOS``, antes de correr nada. No captura nada de lo
    que lanza un algoritmo (p. ej. Greedy y A* sin h(n)): quien llama decide qué hacer.
    """
    if repeticiones < 1:
        raise ValueError(f"repeticiones debe ser al menos 1, no {repeticiones}.")
    nombres = list(dict.fromkeys(algoritmos))
    desconocidos = [nombre for nombre in nombres if nombre not in ALGORITMOS]
    if desconocidos:
        raise ValueError(
            f"No existe el algoritmo {', '.join(map(repr, desconocidos))}. "
            f"Los válidos son: {', '.join(ALGORITMOS)}."
        )
    return [
        _medir(ALGORITMOS[nombre].funcion, espacio, inicio, objetivo, repeticiones, presupuesto_s)
        for nombre in nombres
    ]


def _medir(
    funcion: Callable[..., ResultadoBusqueda],
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    repeticiones: int,
    presupuesto_s: float,
) -> ResultadoBusqueda:
    """El resultado de una corrida con pasos, con la mediana de las corridas sin ellos."""
    resultado = funcion(espacio, inicio, objetivo, registrar=True)
    duraciones: list[float] = []
    acumulado = 0.0
    for _ in range(repeticiones):
        antes = time.perf_counter()
        funcion(espacio, inicio, objetivo, registrar=False)
        duraciones.append(time.perf_counter() - antes)
        acumulado += duraciones[-1]
        if acumulado > presupuesto_s and len(duraciones) >= MIN_CORRIDAS:
            break

    notas = list(resultado.notas)
    if len(duraciones) < repeticiones:
        notas.append(
            f"Tiempo: mediana de {len(duraciones)} corridas "
            f"(límite de {formatear_numero(presupuesto_s)} s)"
        )
    # Si el reloj no distingue la corrida de cero, se informa su resolución: nunca "0 ms".
    resolucion = time.get_clock_info("perf_counter").resolution
    mediana = max(statistics.median(duraciones), resolucion)
    return dataclasses.replace(resultado, tiempo_s=mediana, notas=notas)


def tabla_comparativa(resultados: list[ResultadoBusqueda]) -> pd.DataFrame:
    """Una fila por resultado, en el mismo orden, con las columnas de ``COLUMNAS``.

    ``Ruta`` une los estados con ``→`` y se abrevia si pasa de ``MAX_ESTADOS_RUTA`` estados;
    sin ruta vale ``—``. ``Pasos`` son las aristas de la ruta. Lo que no existe (el costo, los
    pasos o el tiempo de un resultado sin ruta o sin medir) queda como ``NaN`` o ``<NA>``.
    Los tipos de las columnas son siempre los mismos, también sin filas, para que la tabla
    se pueda serializar con Arrow (``st.dataframe``): ``Pasos`` es ``Int64`` (admite ``<NA>``).
    """
    columnas = {
        "Algoritmo": pd.Series([res.algoritmo for res in resultados], dtype=object),
        "¿Encontró ruta?": pd.Series(
            ["Sí" if res.encontrada else "No" for res in resultados], dtype=object
        ),
        "Ruta": pd.Series([_texto_de_ruta(res.ruta) for res in resultados], dtype=object),
        "Costo": pd.Series(
            [math.nan if res.costo is None else res.costo for res in resultados], dtype="float64"
        ),
        "Pasos": pd.Series(
            [len(res.ruta) - 1 if res.ruta else None for res in resultados], dtype="Int64"
        ),
        "Expansiones": pd.Series([res.expansiones for res in resultados], dtype="int64"),
        "Generados": pd.Series([res.generados for res in resultados], dtype="int64"),
        "Tiempo (ms)": pd.Series(
            [math.nan if res.tiempo_s is None else res.tiempo_s * 1000 for res in resultados],
            dtype="float64",
        ),
    }
    return pd.DataFrame(columnas, columns=COLUMNAS)


def _texto_de_ruta(ruta: list[Estado] | None) -> str:
    """Los estados de ``ruta`` unidos con flechas; ``—`` si no hay ruta."""
    if not ruta:
        return SIN_RUTA
    nombres = [describir_estado(estado) for estado in ruta]
    if len(nombres) > MAX_ESTADOS_RUTA:
        principio = nombres[:ESTADOS_A_CADA_LADO]
        final = nombres[-ESTADOS_A_CADA_LADO:]
        nombres = [*principio, "…", *final]
    return SEPARADOR_DE_RUTA.join(nombres)
