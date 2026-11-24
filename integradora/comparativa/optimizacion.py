"""Conclusión automática de las N corridas del algoritmo genético (manual §9.6).

Es la misma estructura de cinco partes que la de la comparación de búsqueda (criterio,
resultados, favorecido, justificación, limitaciones), pero con lo que sí sostiene una tabla
de ``comparar_corridas``: el mejor valor de cada corrida, cuánto cambia de una corrida a otra y
cuándo dejó de mejorar. Con un solo algoritmo no hay un favorecido frente a otro, y se dice.

Solo afirma lo que la evidencia respalda: el óptimo exacto se menciona únicamente en un paisaje
discreto (es el mejor de sus valores); en una función continua no se conoce, y no se dice qué tan
cerca quedó de él. Un valor "iguala" al mejor si difiere de él menos que ``REL_TOL`` (relativo),
por debajo de las cifras con que se muestra.
"""
import math
from typing import Mapping

import pandas as pd

from integradora.busqueda.resultado import formatear_numero
from integradora.comparativa.explicacion import ConclusionAutomatica
from integradora.datos.modelos import ParametrosGA, ProblemaOptimizacion, ProblemaPaisaje

REL_TOL = 1e-6
ABS_TOL = 1e-9

FAVORECIDO = (
    "Ninguno: este experimento ejecuta solo el algoritmo genético, no hay otro algoritmo con "
    "quien contrastarlo."
)


def conclusion_de_corridas(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    tabla: pd.DataFrame,
    resumen: Mapping[str, float],
) -> ConclusionAutomatica:
    """La conclusión de las corridas de ``comparar_corridas`` (``tabla`` y ``resumen``).

    ``problema`` debe ser el mismo con el que se corrieron: de él salen el objetivo, los
    parámetros y, en un paisaje, el óptimo exacto.
    """
    todas = len(tabla)
    valores = [float(valor) for valor in tabla["Mejor fitness"]]
    con_valor = [i for i, valor in enumerate(valores) if math.isfinite(valor)]
    semillas = [int(semilla) for semilla in tabla["Semilla"]]
    rango = _rango_de_semillas(semillas)
    if not con_valor:
        return ConclusionAutomatica(
            criterio=_criterio(problema),
            resultados=f"Ninguna de las {todas} corridas tuvo un individuo evaluable.",
            favorecido=FAVORECIDO,
            justificacion="No hay valores que comparar.",
            limitaciones=(
                "La función falla en todo el dominio de las variables, así que no hay valores "
                "que comparar. " + _limitaciones(problema, todas, rango, semillas[0])
            ),
        )
    return ConclusionAutomatica(
        criterio=_criterio(problema),
        resultados=_resultados(problema, tabla, resumen, con_valor, todas, rango),
        favorecido=FAVORECIDO,
        justificacion=_justificacion(problema, tabla, resumen, [valores[i] for i in con_valor], con_valor),
        limitaciones=_limitaciones(problema, todas, rango, semillas[0]),
    )


def _criterio(problema: ProblemaOptimizacion | ProblemaPaisaje) -> str:
    mejor = "mayor" if problema.objetivo == "max" else "menor"
    return (
        f"Calidad de la solución: el valor de la función objetivo que alcanza cada corrida "
        f"({mejor} es mejor) y cuánto cambia de una corrida a otra."
    )


def _rango_de_semillas(semillas: list[int]) -> str:
    return f"semillas {min(semillas)} a {max(semillas)}" if len(semillas) > 1 else f"semilla {semillas[0]}"


def _resultados(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    tabla: pd.DataFrame,
    resumen: Mapping[str, float],
    con_valor: list[int],
    todas: int,
    rango: str,
) -> str:
    n = len(con_valor)
    if n == 1:
        inicio = f"En una sola corrida con valor ({rango}): valor {formatear_numero(resumen['mejor'])}."
    else:
        inicio = (
            f"En {n} corridas ({rango}): mejor valor {formatear_numero(resumen['mejor'])}, "
            f"peor {formatear_numero(resumen['peor'])}, media {formatear_numero(resumen['media'])}, "
            f"desviación estándar {formatear_numero(resumen['desviacion'])}."
        )
    evaluaciones = tabla["Evaluaciones"].iloc[con_valor]
    bajas, altas = int(evaluaciones.min()), int(evaluaciones.max())
    cuantas = str(bajas) if bajas == altas else f"entre {bajas} y {altas}"
    convergencias = tabla["Generaciones a converger"].iloc[con_valor]
    frases = [
        inicio,
        f"Cada corrida hizo {cuantas} evaluaciones de la función y su mejor valor dejó de cambiar "
        f"entre la generación {int(convergencias.min())} y la {int(convergencias.max())} "
        f"(de {problema.parametros.generaciones} posibles).",
    ]
    sin_valor = todas - n
    if sin_valor:
        verbo = "no tuvo" if sin_valor == 1 else "no tuvieron"
        frases.append(f"{sin_valor} de las {todas} corridas {verbo} valor y no entran al resumen.")
    return " ".join(frases)


def _justificacion(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    tabla: pd.DataFrame,
    resumen: Mapping[str, float],
    valores: list[float],
    con_valor: list[int],
) -> str:
    n = len(valores)
    mejor = resumen["mejor"]
    frases = []
    if n >= 2:
        igualan = sum(_igual(valor, mejor) for valor in valores)
        if igualan == n:
            frases.append(f"Las {n} corridas llegaron al mismo valor ({formatear_numero(mejor)}).")
        else:
            verbo = "igualó" if igualan == 1 else "igualaron"
            frases.append(
                f"{igualan} de {n} corridas {verbo} el mejor valor ({formatear_numero(mejor)}); "
                + _frase_de_desviacion(resumen)
            )
    if isinstance(problema, ProblemaPaisaje):
        frases.append(_frase_del_optimo_exacto(problema, valores))
    frases.append(_frase_de_convergencia(problema, tabla, con_valor))
    return " ".join(frases)


def _igual(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _frase_de_desviacion(resumen: Mapping[str, float]) -> str:
    desviacion, media = resumen["desviacion"], resumen["media"]
    texto = f"la desviación estándar es {formatear_numero(desviacion)}"
    if abs(media) < ABS_TOL:
        return texto + "."
    porcentaje = 100 * desviacion / abs(media)
    if porcentaje < 0.01:
        return texto + " (menos del 0.01 % de la media)."
    return texto + f" ({formatear_numero(round(porcentaje, 2))} % de la media)."


def _frase_del_optimo_exacto(problema: ProblemaPaisaje, valores: list[float]) -> str:
    optimo = max(problema.valores) if problema.objetivo == "max" else min(problema.valores)
    encontraron = sum(_igual(valor, optimo) for valor in valores)
    verbo = "lo encontró" if encontraron == 1 else "lo encontraron"
    return (
        f"El óptimo exacto del paisaje es {formatear_numero(optimo)} (se conoce porque son "
        f"{problema.n} estados): {encontraron} de {len(valores)} corridas {verbo}."
    )


def _frase_de_convergencia(
    problema: ProblemaOptimizacion | ProblemaPaisaje, tabla: pd.DataFrame, con_valor: list[int]
) -> str:
    limite = problema.parametros.generaciones
    n = len(con_valor)
    antes = int((tabla["Generaciones a converger"].iloc[con_valor] < limite).sum())
    if antes == n:
        sujeto = "El mejor valor dejó" if n == 1 else f"Las {n} corridas dejaron"
        return f"{sujeto} de mejorar antes del límite de {limite} generaciones."
    if antes == 0:
        if n == 1:
            return (
                f"En la corrida el mejor valor seguía cambiando al llegar al límite de {limite} "
                "generaciones: podría mejorar con más generaciones."
            )
        return (
            f"En ninguna de las {n} corridas el mejor valor dejó de cambiar antes del límite de "
            f"{limite} generaciones: podría mejorar con más generaciones."
        )
    verbo = "dejó" if antes == 1 else "dejaron"
    return (
        f"{antes} de {n} corridas {verbo} de mejorar antes del límite de {limite} generaciones; "
        "en las otras el mejor valor aún cambiaba al final y podría mejorar con más generaciones."
    )


def _limitaciones(
    problema: ProblemaOptimizacion | ProblemaPaisaje, corridas: int, rango: str, semilla: int
) -> str:
    p: ParametrosGA = problema.parametros
    if corridas == 1:
        frases = [
            f"Es una sola corrida ({rango}): no se puede medir cuánto varía el resultado de una "
            "corrida a otra."
        ]
    else:
        frases = [f"Son {corridas} corridas con las {rango}; otras semillas podrían dar otros valores."]
    frases.append(
        f"Todas usan los mismos parámetros (población {p.poblacion}, {p.generaciones} generaciones, "
        f"cruce {formatear_numero(p.prob_cruce)}, mutación {formatear_numero(p.prob_mutacion)}, "
        f"elitismo {p.elitismo}); con otros parámetros el resultado puede cambiar."
    )
    frases.append(
        "Solo se ejecutó el algoritmo genético: los resultados no dicen si otro algoritmo "
        "lo haría mejor o peor."
    )
    if isinstance(problema, ProblemaOptimizacion):
        frases.append(
            "No se conoce el óptimo exacto de la función, así que no se puede decir qué tan cerca "
            "quedó de él: solo se mide cuánto cambia de una corrida a otra."
        )
        if problema.restricciones:
            frases.append(
                "Con restricciones, el mejor valor de una corrida puede no cumplirlas; eso solo se "
                f"revisa en la corrida individual (semilla {semilla}), no en esta tabla."
            )
    return " ".join(frases)
