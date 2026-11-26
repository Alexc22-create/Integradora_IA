"""Hill Climbing (ascenso de colina) con movimientos laterales y reinicios aleatorios.

Es la búsqueda local que pide el manual para los problemas de optimización: se parte de un
estado, se evalúan **todos** sus vecinos y se pasa al mejor si mejora (ascenso por la máxima
pendiente). Se maximiza siempre por dentro: con ``min`` se niega el valor de la función, igual
que en el genético; lo que se informa es el valor real.

- **Vecindario**: en un paisaje discreto, el estado anterior y el siguiente (``i - 1`` e
  ``i + 1``). En una función, ±un paso en cada variable: 1 si es entera; si es real, la
  fracción ``paso_relativo`` de su rango. Los vecinos fuera de los límites se descartan.
- **Laterales**: si el mejor vecino vale lo mismo que el estado actual (una meseta) se puede
  pasar a él, hasta ``max_laterales`` veces seguidas y sin repetir un estado de esa meseta.
  Cualquier mejora reinicia la cuenta.
- **Reinicios**: cuando ya no hay movimiento posible (óptimo local o meseta agotada) se
  vuelve a empezar desde un estado al azar, hasta ``reinicios`` veces. El mejor estado de todos
  los intentos es el resultado.
- **Restricciones**: igual que en el genético, por penalización (``valor - 1000 × violación``);
  ``factible`` dice si el mejor estado las cumple.

La corrida es determinista: depende solo de la semilla (``random.Random``).
"""
import math
import random
import time
from dataclasses import dataclass

import pandas as pd

from integradora.busqueda.resultado import formatear_numero
from integradora.datos.modelos import ParametrosHC, ProblemaOptimizacion, ProblemaPaisaje
from integradora.optimizacion.genetico import (
    TOLERANCIA_CONVERGENCIA,
    TOLERANCIA_FACTIBLE,
    _MIN_TIEMPO_S,
    _Individuo,
    _Modelo,
    _mismo_valor,
    _resumen,
    texto_de_individuo,
)

# Tipos de fila de la traza (columna "Tipo de movimiento").
INICIO = "inicio"
MEJORA = "mejora"
LATERAL = "lateral"
OPTIMO_LOCAL = "óptimo local"
MESETA = "meseta agotada"
REINICIO = "reinicio"
LIMITE = "límite de iteraciones"


@dataclass
class FilaHC:
    """Una fila de la traza: un estado, los vecinos que se evaluaron y qué se hizo.

    ``vecinos`` son ``(estado, valor)`` con el valor real de la función; ``movimiento`` es el
    estado al que se pasó (``None`` si no hubo movimiento: óptimo local, meseta agotada, un
    reinicio o la fila inicial). ``mejor_valor`` es el mejor valor de todos los intentos hasta
    esa fila y ``evaluaciones`` el acumulado de evaluaciones de la función.
    """

    paso: int
    intento: int  # 0 es el primer intento; cada reinicio suma uno
    estado: dict[str, float]
    valor: float
    vecinos: list[tuple[dict[str, float], float]]
    movimiento: dict[str, float] | None
    tipo: str
    mejor_valor: float
    evaluaciones: int


@dataclass
class ResultadoHC:
    """Resultado de una corrida; ``mejor_valor`` es ``nan`` si nada se pudo evaluar."""

    mejor_estado: dict[str, float]
    mejor_valor: float
    factible: bool
    pasos: list[FilaHC]
    evaluaciones: int
    iteraciones: int  # pasos en los que se evaluó un vecindario
    reinicios_hechos: int
    laterales_hechos: int
    terminacion: str  # "reinicios", "iteraciones" o "optimo" (sin reinicios disponibles)
    tiempo_s: float
    semilla: int


def validar_parametros_hc(parametros: ParametrosHC) -> str | None:
    """El primer problema de ``parametros`` escrito como lo diría la corrida, o ``None``."""
    try:
        _validar(parametros)
    except ValueError as error:
        return str(error)
    return None


def _validar(parametros: ParametrosHC) -> None:
    if parametros.max_laterales < 0:
        raise ValueError(
            f"Los movimientos laterales no pueden ser negativos (valen {parametros.max_laterales})."
        )
    if parametros.reinicios < 0:
        raise ValueError(f"Los reinicios no pueden ser negativos (valen {parametros.reinicios}).")
    if parametros.max_iteraciones < 1:
        raise ValueError(
            f"Debe haber al menos 1 iteración (vale {parametros.max_iteraciones})."
        )
    if not 0 < parametros.paso_relativo <= 1:
        raise ValueError(
            f"El paso relativo debe estar entre 0 (sin incluir) y 1 (vale {parametros.paso_relativo})."
        )


def evaluaciones_esperadas_hc(
    problema: ProblemaOptimizacion | ProblemaPaisaje, parametros: ParametrosHC
) -> int:
    """Tope de evaluaciones de una corrida: un estado por intento más los vecinos de cada paso.

    Es una cota superior (casi nunca se llega a ``max_iteraciones``) y sirve para limitar el
    trabajo antes de empezar.
    """
    variables = 1 if isinstance(problema, ProblemaPaisaje) else len(problema.variables)
    return (parametros.reinicios + 1) + parametros.max_iteraciones * 2 * variables


def _vecindario(
    modelo: _Modelo, genes: list[float], parametros: ParametrosHC
) -> list[list[float]]:
    """Los vecinos de ``genes``: ±un paso en cada variable, dentro de los límites y distintos."""
    vecinos: list[list[float]] = []
    for i, (entera, (bajo, alto)) in enumerate(zip(modelo.enteras, modelo.limites)):
        paso = 1.0 if entera else parametros.paso_relativo * (alto - bajo)
        if paso <= 0:
            continue
        for signo in (-1.0, 1.0):
            nuevo = list(genes)
            nuevo[i] = genes[i] + signo * paso
            nuevo = modelo.reparar(nuevo)
            if nuevo != genes and nuevo not in vecinos:
                vecinos.append(nuevo)
    return vecinos


def ejecutar_hill_climbing(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    parametros: ParametrosHC | None = None,
    semilla: int | None = None,
) -> ResultadoHC:
    """Corre el Hill Climbing sobre una función o un paisaje discreto.

    ``semilla=None`` usa ``problema.parametros.semilla``. Lanza ``ErrorExpresion`` si la
    función o una restricción no compilan y ``ValueError`` si los parámetros no son válidos.
    """
    parametros = ParametrosHC() if parametros is None else parametros
    _validar(parametros)
    modelo = _Modelo(problema)
    semilla = problema.parametros.semilla if semilla is None else semilla
    rng = random.Random(semilla)
    inicio = time.perf_counter()

    filas: list[FilaHC] = []
    evaluaciones = 0
    iteraciones = 0
    laterales_hechos = 0
    intento = 0
    laterales = 0  # seguidos, en la meseta actual
    mejor: _Individuo | None = None
    terminacion = "optimo"

    def registrar(estado: _Individuo, vecinos, movimiento, tipo: str) -> None:
        nonlocal mejor
        if mejor is None or estado.fitness > mejor.fitness:
            mejor = estado
        if movimiento is not None and movimiento.fitness > mejor.fitness:
            mejor = movimiento  # el siguiente estado ya cuenta, aunque el límite lo deje sin fila propia
        filas.append(
            FilaHC(
                paso=len(filas),
                intento=intento,
                estado=modelo.como_dict(estado),
                valor=estado.valor,
                vecinos=[(modelo.como_dict(v), v.valor) for v in vecinos],
                movimiento=None if movimiento is None else modelo.como_dict(movimiento),
                tipo=tipo,
                mejor_valor=mejor.valor,
                evaluaciones=evaluaciones,
            )
        )

    actual = modelo.evaluar(modelo.aleatorio(rng))
    evaluaciones += 1
    registrar(actual, [], None, INICIO)
    meseta = {tuple(actual.genes)}
    while True:
        if iteraciones >= parametros.max_iteraciones:
            terminacion = "iteraciones"
            registrar(actual, [], None, LIMITE)
            break
        vecinos = [modelo.evaluar(g) for g in _vecindario(modelo, actual.genes, parametros)]
        evaluaciones += len(vecinos)
        iteraciones += 1
        mejor_vecino = max(vecinos, key=lambda v: v.fitness) if vecinos else None  # el primero en un empate
        siguiente, tipo = None, ""
        if mejor_vecino is not None and mejor_vecino.fitness > actual.fitness:
            siguiente, tipo = mejor_vecino, MEJORA
            laterales, meseta = 0, set()
        elif mejor_vecino is not None and mejor_vecino.fitness == actual.fitness:
            if laterales < parametros.max_laterales:
                siguiente = next(
                    (v for v in vecinos
                     if v.fitness == actual.fitness and tuple(v.genes) not in meseta),
                    None,
                )
                tipo = LATERAL
        if siguiente is not None:
            registrar(actual, vecinos, siguiente, tipo)
            if tipo == LATERAL:
                laterales += 1
                laterales_hechos += 1
            actual = siguiente
            meseta.add(tuple(actual.genes))
            continue
        # Ningún movimiento posible: óptimo local, o una meseta que ya no deja avanzar.
        sin_salida = mejor_vecino is not None and mejor_vecino.fitness == actual.fitness
        registrar(actual, vecinos, None, MESETA if sin_salida else OPTIMO_LOCAL)
        if intento >= parametros.reinicios:
            terminacion = "reinicios" if parametros.reinicios > 0 else "optimo"
            break
        intento += 1
        actual = modelo.evaluar(modelo.aleatorio(rng))
        evaluaciones += 1
        laterales, meseta = 0, {tuple(actual.genes)}
        registrar(actual, [], None, REINICIO)

    assert mejor is not None
    return ResultadoHC(
        mejor_estado=modelo.como_dict(mejor),
        mejor_valor=mejor.valor,
        factible=mejor.violacion <= TOLERANCIA_FACTIBLE,
        pasos=filas,
        evaluaciones=evaluaciones,
        iteraciones=iteraciones,
        reinicios_hechos=intento,
        laterales_hechos=laterales_hechos,
        terminacion=terminacion,
        tiempo_s=max(time.perf_counter() - inicio, _MIN_TIEMPO_S),
        semilla=semilla,
    )


def paso_de_convergencia(resultado: ResultadoHC) -> int:
    """Primer paso cuyo mejor valor está a ``1e-6 × max(1, |final|)`` del final."""
    filas = resultado.pasos
    final = filas[-1].mejor_valor
    if math.isfinite(final):
        tolerancia = TOLERANCIA_CONVERGENCIA * max(1.0, abs(final))
        for fila in filas:
            if abs(fila.mejor_valor - final) <= tolerancia:
                return fila.paso
    return filas[-1].paso


def comparar_corridas_hc(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    parametros: ParametrosHC | None = None,
    n: int = 10,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Corre ``n`` veces con las semillas ``semilla, semilla + 1, …`` (las mismas que usa
    ``comparar_corridas`` del genético) y las compara.

    Devuelve una fila por corrida (semilla, mejor valor, paso en que dejó de mejorar,
    reinicios, evaluaciones y tiempo en ms) y el resumen del mejor valor (mejor, peor, media y
    desviación estándar poblacional, igual que el del genético).
    """
    if n < 1:
        raise ValueError(f"El número de corridas debe ser al menos 1 (se pidieron {n}).")
    resultados = [
        ejecutar_hill_climbing(problema, parametros, problema.parametros.semilla + i)
        for i in range(n)
    ]
    tabla = pd.DataFrame(
        {
            "Semilla": [r.semilla for r in resultados],
            "Mejor valor": [r.mejor_valor for r in resultados],
            "Paso en que convergió": [paso_de_convergencia(r) for r in resultados],
            "Reinicios": [r.reinicios_hechos for r in resultados],
            "Evaluaciones": [r.evaluaciones for r in resultados],
            "Tiempo (ms)": [r.tiempo_s * 1000 for r in resultados],
        }
    )
    return tabla, _resumen([r.mejor_valor for r in resultados], problema.objetivo)


def _texto_de_valor(valor: float) -> str:
    return "sin valor" if math.isnan(valor) else formatear_numero(valor)


def _texto_de_vecinos(vecinos: list[tuple[dict[str, float], float]]) -> str:
    return "; ".join(f"{texto_de_individuo(e)} → {_texto_de_valor(v)}" for e, v in vecinos)


def tabla_hill_climbing(resultado: ResultadoHC) -> pd.DataFrame:
    """La traza del manual §8.2: una fila por paso con el estado, los vecinos evaluados, el
    movimiento elegido, si fue mejora, lateral o reinicio y el mejor valor hasta ahí.

    Los valores son números (``nan`` si no se pudo evaluar); el resto va como texto para que
    Streamlit pueda convertir la tabla sin columnas mezcladas.
    """
    filas = resultado.pasos
    return pd.DataFrame(
        {
            "Paso": [f.paso for f in filas],
            "Intento": [f.intento for f in filas],
            "Estado actual": [texto_de_individuo(f.estado) for f in filas],
            "Valor actual": [f.valor for f in filas],
            "Vecinos evaluados": [_texto_de_vecinos(f.vecinos) for f in filas],
            "Movimiento elegido": [
                "—" if f.movimiento is None else texto_de_individuo(f.movimiento) for f in filas
            ],
            "Tipo de movimiento": [f.tipo for f in filas],
            "Mejor valor": [f.mejor_valor for f in filas],
            "Evaluaciones acumuladas": [f.evaluaciones for f in filas],
        }
    )


def cambios_del_mejor_hc(resultado: ResultadoHC) -> pd.DataFrame:
    """Los pasos en que cambió el mejor valor: la secuencia de mejores soluciones (evidencia 3).

    Siempre trae el paso 0; después, solo los pasos cuyo mejor valor difiere del anterior.
    """
    filas = []
    anterior = None
    for fila in resultado.pasos:
        if anterior is None or not _mismo_valor(fila.mejor_valor, anterior):
            filas.append(fila)
        anterior = fila.mejor_valor
    return pd.DataFrame(
        {
            "Paso": [f.paso for f in filas],
            "Intento": [f.intento for f in filas],
            "Mejor valor": [f.mejor_valor for f in filas],
            "Estado": [texto_de_individuo(f.estado) for f in filas],
        }
    )


def condicion_de_terminacion_hc(resultado: ResultadoHC) -> str:
    """Por qué terminó la corrida (manual §8.3, evidencia 6), en frases."""
    if resultado.terminacion == "iteraciones":
        frases = [
            f"Límite de iteraciones ({resultado.iteraciones} pasos): se detuvo sin agotar los "
            "reinicios ni llegar a un óptimo local; podría mejorar con más iteraciones."
        ]
    elif resultado.terminacion == "reinicios":
        frases = [
            f"Límite de reinicios ({resultado.reinicios_hechos} reinicios): el último intento "
            "terminó en un óptimo local (o una meseta agotada) y no quedaban más reinicios."
        ]
    else:
        frases = [
            "Óptimo local: ningún vecino mejora y no hay reinicios configurados, así que la "
            "búsqueda termina aquí."
        ]
    if not math.isfinite(resultado.mejor_valor):
        frases.append("Ningún estado se pudo evaluar: no hay solución.")
        return " ".join(frases)
    frases.append(
        f"Movimientos laterales hechos: {resultado.laterales_hechos}. "
        f"El mejor valor dejó de cambiar en el paso {paso_de_convergencia(resultado)}."
    )
    if not resultado.factible:
        frases.append("El mejor estado no cumple todas las restricciones.")
    return " ".join(frases)
