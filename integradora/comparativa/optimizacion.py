"""Conclusión automática de las corridas de optimización (manual §9.6).

Hay dos conclusiones: ``conclusion_hc_vs_genetico`` compara el Hill Climbing con el genético
(es la que muestra la pantalla de optimización) y ``conclusion_de_corridas`` resume solo las N
corridas del genético.

``conclusion_de_corridas``: las N corridas del algoritmo genético.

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
from dataclasses import dataclass

from integradora.comparativa.tabla import Condicion
from integradora.datos.modelos import (
    ParametrosGA,
    ParametrosHC,
    ProblemaOptimizacion,
    ProblemaPaisaje,
)
from integradora.optimizacion.genetico import comparar_corridas
from integradora.optimizacion.hill_climbing import comparar_corridas_hc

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


# ---------------------------------------------------------------------------
# Hill Climbing contra genético
# ---------------------------------------------------------------------------

HC = "Hill Climbing"
GA = "Genético"
# Los dos algoritmos "empatan en evaluaciones" si sus medias difieren menos de esta fracción.
EMPATE_EVALUACIONES = 0.10


@dataclass
class ComparacionOptimizacion:
    """Las N corridas de cada algoritmo, con las mismas semillas, listas para comparar.

    ``tabla_hc`` y ``tabla_ga`` son las de ``comparar_corridas_hc`` y ``comparar_corridas``;
    ``resumen_hc`` y ``resumen_ga``, su mejor, peor, media y desviación.
    """

    tabla_hc: pd.DataFrame
    resumen_hc: dict[str, float]
    tabla_ga: pd.DataFrame
    resumen_ga: dict[str, float]


def comparar_hc_y_genetico(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    parametros_hc: ParametrosHC | None = None,
    n: int = 10,
) -> ComparacionOptimizacion:
    """Corre ``n`` veces cada algoritmo con las semillas ``semilla, semilla + 1, …``."""
    tabla_hc, resumen_hc = comparar_corridas_hc(problema, parametros_hc, n)
    tabla_ga, resumen_ga = comparar_corridas(problema, n)
    return ComparacionOptimizacion(tabla_hc, resumen_hc, tabla_ga, resumen_ga)


def _valores(tabla: pd.DataFrame, columna: str) -> list[float]:
    return [float(v) for v in tabla[columna]]


def _con_valor(valores: list[float]) -> list[float]:
    return [v for v in valores if math.isfinite(v)]


def _media_de(tabla: pd.DataFrame, columna: str, con_valor: list[int]) -> float:
    datos = [float(tabla[columna].iloc[i]) for i in con_valor]
    return math.fsum(datos) / len(datos) if datos else math.nan


def tabla_de_resumen(comparacion: ComparacionOptimizacion, objetivo: str = "max") -> pd.DataFrame:
    """Una fila por algoritmo: mejor, peor, media y desviación del mejor valor, evaluaciones y
    tiempo medios, y cuántas corridas igualaron el mejor valor de las dos."""
    mejor_global = _mejor_global(comparacion, objetivo)
    filas = []
    for nombre, tabla, resumen, columna in (
        (HC, comparacion.tabla_hc, comparacion.resumen_hc, "Mejor valor"),
        (GA, comparacion.tabla_ga, comparacion.resumen_ga, "Mejor fitness"),
    ):
        valores = _valores(tabla, columna)
        con_valor = [i for i, v in enumerate(valores) if math.isfinite(v)]
        filas.append(
            {
                "Algoritmo": nombre,
                "Mejor valor": resumen["mejor"],
                "Peor valor": resumen["peor"],
                "Media": resumen["media"],
                "Desviación estándar": resumen["desviacion"],
                "Evaluaciones (media)": _media_de(tabla, "Evaluaciones", con_valor)
                if con_valor else math.nan,
                "Tiempo medio (ms)": _media_de(tabla, "Tiempo (ms)", con_valor)
                if con_valor else math.nan,
                "Corridas en el mejor valor": sum(
                    _igual(valores[i], mejor_global) for i in con_valor
                ) if mejor_global is not None else 0,
            }
        )
    return pd.DataFrame(filas)


def _mejor_global(comparacion: ComparacionOptimizacion, objetivo: str | None) -> float | None:
    """El mejor valor visto por cualquiera de los dos (el mayor, salvo que ``objetivo`` sea min)."""
    candidatos = [
        valor
        for valor in (comparacion.resumen_hc["mejor"], comparacion.resumen_ga["mejor"])
        if math.isfinite(valor)
    ]
    if not candidatos:
        return None
    return min(candidatos) if objetivo == "min" else max(candidatos)


def condiciones_de_hill_climbing(parametros: ParametrosHC) -> list[Condicion]:
    """Las condiciones del Hill Climbing que se suman a las del registro de la comparación."""
    return [
        Condicion("HC: movimientos laterales", str(parametros.max_laterales), False),
        Condicion("HC: reinicios", str(parametros.reinicios), False),
        Condicion("HC: iteraciones máximas", str(parametros.max_iteraciones), False),
        Condicion(
            "HC: paso (variables reales)",
            f"{formatear_numero(parametros.paso_relativo)} del rango de cada variable; "
            "las enteras y el paisaje avanzan de uno en uno",
            False,
        ),
    ]


def conclusion_hc_vs_genetico(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    comparacion: ComparacionOptimizacion,
    parametros_hc: ParametrosHC,
) -> ConclusionAutomatica:
    """La conclusión de comparar el Hill Climbing con el genético en N corridas.

    Cinco partes (manual §9.6). Primero decide por la calidad del valor (la media del mejor
    valor de cada corrida, según el objetivo) y, si empatan, por las evaluaciones; reconoce
    los empates en vez de inventar un ganador. El óptimo exacto se menciona solo en un
    paisaje discreto, donde se conoce.
    """
    hc = _valores(comparacion.tabla_hc, "Mejor valor")
    ga = _valores(comparacion.tabla_ga, "Mejor fitness")
    semillas = [int(s) for s in comparacion.tabla_hc["Semilla"]]
    rango = _rango_de_semillas(semillas)
    criterio = (
        f"Calidad de la solución: el valor de la función que alcanza cada algoritmo "
        f"({'mayor' if problema.objetivo == 'max' else 'menor'} es mejor), medido por la media "
        "de sus corridas; si empatan, el trabajo que cuesta (evaluaciones de la función)."
    )
    limitaciones = _limitaciones_comparacion(problema, parametros_hc, len(semillas), rango, semillas[0])
    hc_ok, ga_ok = _con_valor(hc), _con_valor(ga)
    if not hc_ok or not ga_ok:
        faltan = HC if not hc_ok else GA
        if not hc_ok and not ga_ok:
            faltan = "Ninguno de los dos algoritmos"
        return ConclusionAutomatica(
            criterio=criterio,
            resultados=f"{faltan} no tuvo ninguna corrida con un estado evaluable.",
            favorecido="Ninguno: no hay valores de los dos algoritmos que comparar.",
            justificacion="Sin valores de ambos lados no se puede decir cuál es mejor.",
            limitaciones=limitaciones,
        )
    resumen_hc, resumen_ga = comparacion.resumen_hc, comparacion.resumen_ga
    mejor_global = _mejor_global(comparacion, problema.objetivo)
    assert mejor_global is not None
    evaluaciones = {
        HC: _media_de(comparacion.tabla_hc, "Evaluaciones", [i for i, v in enumerate(hc) if math.isfinite(v)]),
        GA: _media_de(comparacion.tabla_ga, "Evaluaciones", [i for i, v in enumerate(ga) if math.isfinite(v)]),
    }
    return ConclusionAutomatica(
        criterio=criterio,
        resultados=(
            f"En {len(semillas)} corridas por algoritmo ({rango}). "
            f"{HC}: mejor {formatear_numero(resumen_hc['mejor'])}, peor {formatear_numero(resumen_hc['peor'])}, "
            f"media {formatear_numero(resumen_hc['media'])}, desviación {formatear_numero(resumen_hc['desviacion'])}, "
            f"{formatear_numero(round(evaluaciones[HC]))} evaluaciones en promedio. "
            f"{GA}: mejor {formatear_numero(resumen_ga['mejor'])}, peor {formatear_numero(resumen_ga['peor'])}, "
            f"media {formatear_numero(resumen_ga['media'])}, desviación {formatear_numero(resumen_ga['desviacion'])}, "
            f"{formatear_numero(round(evaluaciones[GA]))} evaluaciones en promedio."
        ),
        favorecido=_favorecido(problema, resumen_hc, resumen_ga, evaluaciones),
        justificacion=_justificacion_comparacion(
            problema, hc_ok, ga_ok, mejor_global, resumen_hc, resumen_ga, evaluaciones
        ),
        limitaciones=limitaciones,
    )


def _mejor_media(objetivo: str, a: float, b: float) -> bool:
    """``a`` es una media claramente mejor que ``b`` (no solo igual dentro de la tolerancia)."""
    if _igual(a, b):
        return False
    return a > b if objetivo == "max" else a < b


def _favorecido(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    resumen_hc: Mapping[str, float],
    resumen_ga: Mapping[str, float],
    evaluaciones: Mapping[str, float],
) -> str:
    if _mejor_media(problema.objetivo, resumen_hc["media"], resumen_ga["media"]):
        return f"{HC}: su media del mejor valor es mejor que la del genético."
    if _mejor_media(problema.objetivo, resumen_ga["media"], resumen_hc["media"]):
        return f"{GA}: su media del mejor valor es mejor que la del Hill Climbing."
    hc, ga = evaluaciones[HC], evaluaciones[GA]
    base = (
        "Empate en calidad: los dos tienen la misma media del mejor valor "
        f"({formatear_numero(resumen_hc['media'])})."
    )
    if abs(hc - ga) <= EMPATE_EVALUACIONES * max(hc, ga):
        return base + " También empatan en evaluaciones: no hay un favorecido."
    menos, mas = (HC, GA) if hc < ga else (GA, HC)
    return (
        base + f" Por el criterio de desempate (evaluaciones) se favorece a {menos}, que usó "
        f"{formatear_numero(round(min(hc, ga)))} frente a {formatear_numero(round(max(hc, ga)))} de {mas}."
    )


def _justificacion_comparacion(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    hc: list[float],
    ga: list[float],
    mejor_global: float,
    resumen_hc: Mapping[str, float],
    resumen_ga: Mapping[str, float],
    evaluaciones: Mapping[str, float],
) -> str:
    n_hc = sum(_igual(v, mejor_global) for v in hc)
    n_ga = sum(_igual(v, mejor_global) for v in ga)
    frases = [
        f"El mejor valor visto entre los dos fue {formatear_numero(mejor_global)}: lo alcanzó el "
        f"Hill Climbing en {n_hc} de {len(hc)} corridas y el genético en {n_ga} de {len(ga)}."
    ]
    if isinstance(problema, ProblemaPaisaje):
        optimo = max(problema.valores) if problema.objetivo == "max" else min(problema.valores)
        frases.append(
            f"El óptimo exacto del paisaje es {formatear_numero(optimo)} (se conoce porque son "
            f"{problema.n} estados): lo encontró el Hill Climbing en "
            f"{sum(_igual(v, optimo) for v in hc)} de {len(hc)} corridas y el genético en "
            f"{sum(_igual(v, optimo) for v in ga)} de {len(ga)}."
        )
    if resumen_hc["desviacion"] > resumen_ga["desviacion"] and not _igual(
        resumen_hc["desviacion"], resumen_ga["desviacion"]
    ):
        frases.append("El Hill Climbing varió más de una corrida a otra (mayor desviación).")
    elif resumen_ga["desviacion"] > resumen_hc["desviacion"] and not _igual(
        resumen_hc["desviacion"], resumen_ga["desviacion"]
    ):
        frases.append("El genético varió más de una corrida a otra (mayor desviación).")
    else:
        frases.append("Los dos variaron lo mismo de una corrida a otra.")
    hc_e, ga_e = evaluaciones[HC], evaluaciones[GA]
    if hc_e > 0 and ga_e > 0 and not math.isclose(hc_e, ga_e, rel_tol=0.01):
        mas, menos = (GA, HC) if ga_e > hc_e else (HC, GA)
        factor = max(hc_e, ga_e) / min(hc_e, ga_e)
        frases.append(
            f"{mas} necesitó unas {formatear_numero(round(factor, 1))} veces las evaluaciones de {menos}."
        )
    return " ".join(frases)


def _limitaciones_comparacion(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    parametros_hc: ParametrosHC,
    corridas: int,
    rango: str,
    semilla: int,
) -> str:
    p: ParametrosGA = problema.parametros
    frases = []
    if corridas == 1:
        frases.append(f"Es una sola corrida por algoritmo ({rango}): no mide cuánto varían.")
    else:
        frases.append(f"Son {corridas} corridas por algoritmo con las {rango}; otras semillas podrían dar otros valores.")
    frases.append(
        f"Hill Climbing: {parametros_hc.max_laterales} laterales, {parametros_hc.reinicios} "
        f"reinicios, hasta {parametros_hc.max_iteraciones} iteraciones. Genético: población "
        f"{p.poblacion}, {p.generaciones} generaciones, cruce {formatear_numero(p.prob_cruce)}, "
        f"mutación {formatear_numero(p.prob_mutacion)}, elitismo {p.elitismo}. Con otros "
        "parámetros el resultado puede cambiar."
    )
    frases.append(
        "Una evaluación cuesta lo mismo en los dos, pero el tiempo también incluye el trabajo "
        "propio de cada algoritmo; la comparación es de este problema, no de los algoritmos en general."
    )
    if isinstance(problema, ProblemaOptimizacion):
        frases.append(
            "No se conoce el óptimo exacto de la función: solo se compara contra el mejor valor "
            "que encontró alguno de los dos. En variables reales el Hill Climbing avanza en pasos "
            f"de {formatear_numero(parametros_hc.paso_relativo)} del rango, así que no llega al "
            "óptimo exacto."
        )
        if problema.restricciones:
            frases.append(
                "Con restricciones, el mejor valor de una corrida puede no cumplirlas; eso solo se "
                f"revisa en la corrida individual (semilla {semilla}), no en esta tabla."
            )
    return " ".join(frases)
