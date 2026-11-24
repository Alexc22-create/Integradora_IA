"""Pruebas de la conclusión automática de las corridas del genético (manual §9.6)."""
import dataclasses
import math

import pandas as pd
import pytest

from integradora.comparativa.explicacion import ConclusionAutomatica
from integradora.comparativa.optimizacion import conclusion_de_corridas
from integradora.datos.cargador import cargar_ejemplo
from integradora.optimizacion.genetico import comparar_corridas
from tests.utiles import problema_optimizacion


@pytest.fixture(scope="module")
def paisaje():
    return cargar_ejemplo("optimizacion_paisaje.json").problema


@pytest.fixture(scope="module")
def funcion():
    return cargar_ejemplo("optimizacion_funcion.json").problema


def tabla_de(valores, convergencias=None, semilla=42) -> pd.DataFrame:
    """Una tabla como la de ``comparar_corridas``, con los valores que cada prueba necesita."""
    n = len(valores)
    return pd.DataFrame(
        {
            "Semilla": list(range(semilla, semilla + n)),
            "Mejor fitness": valores,
            "Generaciones a converger": convergencias or [10] * n,
            "Evaluaciones": [7020] * n,
            "Tiempo (ms)": [70.0] * n,
        }
    )


def resumen_de(valores, objetivo="max") -> dict[str, float]:
    validos = [v for v in valores if not math.isnan(v)]
    if not validos:
        return {k: math.nan for k in ("mejor", "peor", "media", "desviacion")}
    media = sum(validos) / len(validos)
    desviacion = math.sqrt(sum((v - media) ** 2 for v in validos) / len(validos))
    mejor, peor = (max(validos), min(validos)) if objetivo == "max" else (min(validos), max(validos))
    return {"mejor": mejor, "peor": peor, "media": media, "desviacion": desviacion}


def conclusion(problema, valores, convergencias=None, semilla=42) -> ConclusionAutomatica:
    return conclusion_de_corridas(
        problema, tabla_de(valores, convergencias, semilla), resumen_de(valores, problema.objetivo)
    )


def test_tiene_las_cinco_partes_en_el_orden_del_manual(funcion):
    tabla, resumen = comparar_corridas(funcion, 5)
    resultado = conclusion_de_corridas(funcion, tabla, resumen)
    assert isinstance(resultado, ConclusionAutomatica)
    lineas = resultado.como_texto().splitlines()
    assert [linea.split(":")[0] for linea in lineas] == [
        "Criterio", "Resultados", "Favorecido", "Justificación", "Limitaciones",
    ]
    assert all(parte.strip() for parte in (
        resultado.criterio, resultado.resultados, resultado.favorecido,
        resultado.justificacion, resultado.limitaciones,
    ))


def test_es_determinista(funcion):
    tabla, resumen = comparar_corridas(funcion, 5)
    assert conclusion_de_corridas(funcion, tabla, resumen) == conclusion_de_corridas(funcion, tabla, resumen)


def test_el_criterio_dice_si_mayor_o_menor_es_mejor(funcion):
    assert "mayor es mejor" in conclusion(funcion, [9.0, 10.0]).criterio
    minimo = problema_optimizacion("x**2", {"x": (-5, 5)}, objetivo="min")
    assert "menor es mejor" in conclusion(minimo, [0.5, 0.1]).criterio


def test_los_resultados_traen_los_numeros_del_resumen_y_el_rango_de_semillas(funcion):
    tabla, resumen = comparar_corridas(funcion, 10)
    texto = conclusion_de_corridas(funcion, tabla, resumen).resultados
    assert "10 corridas" in texto and "semillas 42 a 51" in texto
    for nombre in ("mejor", "peor", "media", "desviacion"):
        assert f"{resumen[nombre]:g}" in texto
    assert f"{int(tabla['Evaluaciones'].iloc[0])} evaluaciones" in texto


def test_el_paisaje_conoce_su_optimo_exacto_y_cuenta_las_corridas_que_lo_encontraron(paisaje):
    tabla, resumen = comparar_corridas(paisaje, 10)
    encontraron = int((tabla["Mejor fitness"] == 12).sum())
    resultado = conclusion_de_corridas(paisaje, tabla, resumen)
    assert "óptimo exacto del paisaje es 12" in resultado.justificacion
    assert f"{encontraron} de 10 corridas" in resultado.justificacion
    assert "No se conoce el óptimo exacto" not in resultado.limitaciones


def test_el_paisaje_minimizado_usa_el_menor_valor():
    paisaje = cargar_ejemplo("optimizacion_paisaje.json").problema
    minimizar = dataclasses.replace(paisaje, objetivo="min")
    resultado = conclusion(minimizar, [1.0, 1.0, 3.0])
    assert "óptimo exacto del paisaje es 1" in resultado.justificacion
    assert "2 de 3 corridas" in resultado.justificacion


def test_la_funcion_no_afirma_cercania_al_optimo(funcion):
    resultado = conclusion(funcion, [9.9, 10.0, 10.0])
    assert "No se conoce el óptimo exacto" in resultado.limitaciones
    assert "óptimo exacto de" not in resultado.justificacion
    assert "cerca del óptimo" not in resultado.justificacion


def test_corridas_iguales_se_dicen_iguales(funcion):
    resultado = conclusion(funcion, [5.0, 5.0, 5.0, 5.0])
    assert "Las 4 corridas llegaron al mismo valor (5)" in resultado.justificacion


def test_corridas_distintas_dicen_cuantas_igualaron_el_mejor_y_la_desviacion_relativa(funcion):
    resultado = conclusion(funcion, [10.0, 10.0, 9.0, 8.0])
    assert "2 de 4 corridas igualaron el mejor valor (10)" in resultado.justificacion
    desviacion = resumen_de([10.0, 10.0, 9.0, 8.0])
    assert f"{desviacion['desviacion']:g}" in resultado.justificacion
    assert "% de la media" in resultado.justificacion


def test_cuenta_las_corridas_que_dejaron_de_mejorar_antes_del_limite(funcion):
    limite = funcion.parametros.generaciones  # 120
    resultado = conclusion(funcion, [10.0] * 4, convergencias=[30, 45, limite, limite])
    assert f"2 de 4 corridas dejaron de mejorar antes del límite de {limite} generaciones" in resultado.justificacion
    todas = conclusion(funcion, [10.0] * 3, convergencias=[limite] * 3)
    assert "podría mejorar con más generaciones" in todas.justificacion
    ninguna = conclusion(funcion, [10.0] * 3, convergencias=[3, 4, 5])
    assert "Las 3 corridas dejaron de mejorar antes del límite" in ninguna.justificacion


def test_no_hay_favorecido_porque_es_un_solo_algoritmo(funcion):
    texto = conclusion(funcion, [9.0, 10.0]).favorecido
    assert texto.startswith("Ninguno")
    assert "solo el algoritmo genético" in texto


def test_las_limitaciones_dicen_semillas_parametros_y_que_es_un_solo_algoritmo(funcion):
    texto = conclusion(funcion, [9.0, 10.0, 10.0]).limitaciones
    assert "3 corridas" in texto and "semillas 42 a 44" in texto
    p = funcion.parametros
    assert f"población {p.poblacion}" in texto and f"{p.generaciones} generaciones" in texto
    assert "otro algoritmo" in texto


def test_con_restricciones_dice_que_la_factibilidad_solo_se_ve_en_la_corrida_individual():
    con = problema_optimizacion("x", {"x": (0, 1)}, restricciones=["x <= 0.5"])
    sin = problema_optimizacion("x", {"x": (0, 1)})
    assert "restricciones" in conclusion(con, [0.5, 0.4]).limitaciones
    assert "restricciones" not in conclusion(sin, [1.0, 0.9]).limitaciones


def test_algunas_corridas_sin_valor_se_cuentan_y_no_entran_al_resumen(funcion):
    resultado = conclusion(funcion, [10.0, math.nan, 9.0, math.nan])
    assert "2 de las 4 corridas no tuvieron valor" in resultado.resultados
    assert "2 de 2 corridas" not in resultado.justificacion  # las vacías no cuentan como corridas con valor
    assert "1 de 2 corridas igualó el mejor valor" in resultado.justificacion or (
        "1 de 2 corridas igualaron" in resultado.justificacion
    )


def test_ninguna_corrida_con_valor_no_es_un_error(funcion):
    resultado = conclusion(funcion, [math.nan, math.nan, math.nan])
    assert "Ninguna de las 3 corridas tuvo un individuo evaluable" in resultado.resultados
    assert resultado.favorecido.startswith("Ninguno")
    assert "nan" not in resultado.como_texto()
    assert "falla en todo el dominio" in resultado.limitaciones


def test_una_sola_corrida_no_mide_variacion(funcion):
    resultado = conclusion(funcion, [10.0])
    assert "una sola corrida" in resultado.limitaciones
    assert "desviación" not in resultado.justificacion


def test_el_texto_no_usa_palabras_que_la_evidencia_no_sostiene(funcion):
    texto = conclusion(funcion, [10.0, 9.9, 9.8, 10.0]).como_texto().lower()
    for palabra in ("garantiza", "siempre", "óptimo global", "mejor algoritmo"):
        assert palabra not in texto


def test_una_sola_corrida_que_seguia_cambiando_al_limite(funcion):
    limite = funcion.parametros.generaciones
    resultado = conclusion(funcion, [10.0], convergencias=[limite])
    assert "En la corrida el mejor valor seguía cambiando" in resultado.justificacion
