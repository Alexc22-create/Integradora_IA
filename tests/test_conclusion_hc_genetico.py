"""La comparación Hill Climbing contra genético: tabla de resumen y conclusión de cinco partes."""
import dataclasses

import pytest

from integradora.comparativa.explicacion import ConclusionAutomatica
from integradora.comparativa.optimizacion import (
    ComparacionOptimizacion,
    comparar_hc_y_genetico,
    conclusion_hc_vs_genetico,
    condiciones_de_hill_climbing,
    tabla_de_resumen,
)
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import ParametrosHC
from tests.utiles import problema_optimizacion

HC = ParametrosHC()


@pytest.fixture(scope="module")
def paisaje():
    return cargar_ejemplo("optimizacion_paisaje.json").problema


@pytest.fixture(scope="module")
def funcion():
    return cargar_ejemplo("optimizacion_funcion.json").problema


@pytest.fixture(scope="module")
def comparacion_paisaje(paisaje):
    return comparar_hc_y_genetico(paisaje, HC, 10)


@pytest.fixture(scope="module")
def comparacion_funcion(funcion):
    return comparar_hc_y_genetico(funcion, HC, 10)


def test_las_dos_tablas_usan_las_mismas_semillas(comparacion_funcion, funcion):
    esperadas = [funcion.parametros.semilla + i for i in range(10)]
    assert list(comparacion_funcion.tabla_hc["Semilla"]) == esperadas
    assert list(comparacion_funcion.tabla_ga["Semilla"]) == esperadas


def test_tiene_las_cinco_partes_en_el_orden_del_manual(funcion, comparacion_funcion):
    c = conclusion_hc_vs_genetico(funcion, comparacion_funcion, HC)
    assert isinstance(c, ConclusionAutomatica)
    assert [f.name for f in dataclasses.fields(c)] == [
        "criterio", "resultados", "favorecido", "justificacion", "limitaciones",
    ]
    assert all(getattr(c, f.name).strip() for f in dataclasses.fields(c))


def test_es_determinista(funcion, comparacion_funcion):
    assert conclusion_hc_vs_genetico(funcion, comparacion_funcion, HC) == conclusion_hc_vs_genetico(
        funcion, comparar_hc_y_genetico(funcion, HC, 10), HC
    )


def test_el_criterio_dice_si_mayor_o_menor_es_mejor(funcion):
    assert "mayor es mejor" in conclusion_hc_vs_genetico(
        funcion, comparar_hc_y_genetico(funcion, HC, 2), HC
    ).criterio
    minimo = problema_optimizacion("x**2", {"x": (-5, 5)}, objetivo="min")
    assert "menor es mejor" in conclusion_hc_vs_genetico(
        minimo, comparar_hc_y_genetico(minimo, HC, 2), HC
    ).criterio


def test_los_resultados_nombran_a_los_dos_con_su_rango_de_semillas(funcion, comparacion_funcion):
    texto = conclusion_hc_vs_genetico(funcion, comparacion_funcion, HC).resultados
    assert "Hill Climbing: mejor" in texto and "Genético: mejor" in texto
    assert "10 corridas por algoritmo" in texto and "evaluaciones en promedio" in texto


def test_en_la_funcion_el_hc_con_paso_fijo_no_llega_al_optimo_y_gana_el_genetico(
    funcion, comparacion_funcion
):
    c = conclusion_hc_vs_genetico(funcion, comparacion_funcion, HC)
    assert c.favorecido.startswith("Genético")
    assert "No se conoce el óptimo exacto" in c.limitaciones  # no afirma cercanía al óptimo
    assert "óptimo exacto del paisaje" not in c.justificacion


def test_en_el_paisaje_se_conoce_el_optimo_y_empatan_en_calidad(paisaje, comparacion_paisaje):
    c = conclusion_hc_vs_genetico(paisaje, comparacion_paisaje, HC)
    assert "óptimo exacto del paisaje es 12" in c.justificacion
    assert c.favorecido.startswith("Empate en calidad")
    assert "desempate" in c.favorecido and "Hill Climbing" in c.favorecido  # menos evaluaciones


def test_el_paisaje_minimizado_usa_el_menor_valor(paisaje):
    minimo = dataclasses.replace(paisaje, objetivo="min")
    c = conclusion_hc_vs_genetico(minimo, comparar_hc_y_genetico(minimo, HC, 3), HC)
    assert "óptimo exacto del paisaje es 1 " in c.justificacion


def test_la_meseta_muestra_que_el_hc_sin_reinicios_se_queda_atras():
    meseta = cargar_ejemplo("optimizacion_meseta.json").problema
    sin = comparar_hc_y_genetico(meseta, ParametrosHC(reinicios=0, max_laterales=2), 10)
    con = comparar_hc_y_genetico(meseta, ParametrosHC(reinicios=5, max_laterales=2), 10)
    assert sin.resumen_hc["media"] < con.resumen_hc["media"]
    assert con.resumen_hc["mejor"] == 14
    texto = conclusion_hc_vs_genetico(meseta, sin, ParametrosHC(reinicios=0, max_laterales=2))
    assert "0 reinicios" in texto.limitaciones


def test_las_limitaciones_dicen_semillas_y_parametros_de_ambos(funcion, comparacion_funcion):
    texto = conclusion_hc_vs_genetico(funcion, comparacion_funcion, HC).limitaciones
    assert "10 corridas por algoritmo" in texto
    assert f"{HC.reinicios} reinicios" in texto and f"población {funcion.parametros.poblacion}" in texto
    assert "no de los algoritmos en general" in texto


def test_con_restricciones_dice_que_la_factibilidad_solo_se_ve_en_la_corrida_individual():
    con = problema_optimizacion(
        "x + y", {"x": (0, 10), "y": (0, 10)}, restricciones=["x + y <= 8"], generaciones=20
    )
    texto = conclusion_hc_vs_genetico(con, comparar_hc_y_genetico(con, HC, 2), HC).limitaciones
    assert "restricciones" in texto and "corrida individual" in texto


def test_una_sola_corrida_no_mide_variacion(funcion):
    c = conclusion_hc_vs_genetico(funcion, comparar_hc_y_genetico(funcion, HC, 1), HC)
    assert "una sola corrida por algoritmo" in c.limitaciones


def test_sin_valores_en_un_algoritmo_no_hay_favorecido(funcion, comparacion_funcion):
    vacia = dataclasses.replace(
        comparacion_funcion,
        tabla_hc=comparacion_funcion.tabla_hc.assign(**{"Mejor valor": float("nan")}),
    )
    c = conclusion_hc_vs_genetico(funcion, vacia, HC)
    assert c.favorecido.startswith("Ninguno") and "Hill Climbing no tuvo" in c.resultados


def test_la_tabla_de_resumen_trae_una_fila_por_algoritmo(comparacion_funcion):
    tabla = tabla_de_resumen(comparacion_funcion)
    assert list(tabla["Algoritmo"]) == ["Hill Climbing", "Genético"]
    for columna in ("Mejor valor", "Peor valor", "Media", "Desviación estándar",
                    "Evaluaciones (media)", "Tiempo medio (ms)", "Corridas en el mejor valor"):
        assert columna in tabla.columns


def test_el_texto_no_usa_palabras_que_la_evidencia_no_sostiene(funcion, comparacion_funcion):
    c = conclusion_hc_vs_genetico(funcion, comparacion_funcion, HC)
    texto = " ".join(getattr(c, f.name) for f in dataclasses.fields(c)).lower()
    for palabra in ("garantiza", "siempre encuentra", "demuestra que", "el mejor algoritmo"):
        assert palabra not in texto


def test_las_condiciones_del_hill_climbing_se_muestran(funcion):
    nombres = [c.nombre for c in condiciones_de_hill_climbing(HC)]
    assert any("laterales" in n for n in nombres) and any("reinicios" in n for n in nombres)
