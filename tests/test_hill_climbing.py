"""Hill Climbing: ascenso, laterales, reinicios, máximo/mínimo, restricciones y determinismo."""
import pytest

from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import ParametrosHC
from integradora.optimizacion.hill_climbing import (
    comparar_corridas_hc,
    condicion_de_terminacion_hc,
    ejecutar_hill_climbing,
    evaluaciones_esperadas_hc,
    tabla_hill_climbing,
    validar_parametros_hc,
)
from tests.utiles import problema_optimizacion


def meseta():
    return cargar_ejemplo("optimizacion_meseta.json").problema


def test_sin_reinicios_se_queda_en_el_optimo_local_y_con_reinicios_llega_al_maximo():
    problema = meseta()
    sin = ejecutar_hill_climbing(problema, ParametrosHC(reinicios=0, max_laterales=2))
    con = ejecutar_hill_climbing(problema, ParametrosHC(reinicios=5, max_laterales=2))
    assert sin.mejor_valor == 6 and sin.terminacion == "optimo"
    assert con.mejor_valor == 14 and con.mejor_estado == {"x": 13.0}
    assert con.reinicios_hechos == 5 and con.terminacion == "reinicios"


def test_los_laterales_cruzan_la_meseta():
    problema = meseta()
    sin = ejecutar_hill_climbing(problema, ParametrosHC(reinicios=0, max_laterales=0), semilla=0)
    assert sin.laterales_hechos == 0
    # Con laterales suficientes, un inicio en la meseta (x = 5..8) la cruza y sube.
    mejores = [
        ejecutar_hill_climbing(problema, ParametrosHC(reinicios=0, max_laterales=6), semilla=s)
        for s in range(30)
    ]
    assert any(r.laterales_hechos > 0 for r in mejores)
    assert any(r.mejor_valor == 14 for r in mejores)


def test_es_determinista_con_la_misma_semilla():
    problema = meseta()
    a = ejecutar_hill_climbing(problema, semilla=3)
    b = ejecutar_hill_climbing(problema, semilla=3)
    assert (a.mejor_estado, a.mejor_valor, a.evaluaciones) == (b.mejor_estado, b.mejor_valor, b.evaluaciones)
    assert len(a.pasos) == len(b.pasos)


def test_funcion_continua_llega_cerca_del_optimo():
    problema = cargar_ejemplo("optimizacion_funcion.json").problema
    r = ejecutar_hill_climbing(problema)
    assert r.factible and abs(r.mejor_estado["x"] - 3) < 0.2 and abs(r.mejor_estado["y"] + 1) < 0.2
    assert r.mejor_valor == pytest.approx(10, abs=0.1)


def test_minimizar_devuelve_el_valor_real():
    problema = problema_optimizacion("x**2 + y**2 + 1", {"x": (-5, 5), "y": (-5, 5)}, objetivo="min")
    r = ejecutar_hill_climbing(problema)
    assert 1 <= r.mejor_valor < 1.1


def test_respeta_las_restricciones():
    problema = problema_optimizacion(
        "x + y", {"x": (0, 10), "y": (0, 10)}, restricciones=["x + y <= 8"]
    )
    r = ejecutar_hill_climbing(problema)
    assert r.factible and r.mejor_estado["x"] + r.mejor_estado["y"] <= 8 + 1e-9


def test_variable_entera_se_mueve_de_uno_en_uno():
    problema = problema_optimizacion("-(x - 4)**2", {"x": (0, 10, "entero")})
    r = ejecutar_hill_climbing(problema)
    assert r.mejor_estado == {"x": 4.0} and r.mejor_valor == 0


def test_el_tope_de_iteraciones_termina_y_se_dice():
    problema = problema_optimizacion("x", {"x": (0, 1000, "entero")})
    r = ejecutar_hill_climbing(problema, ParametrosHC(reinicios=0, max_iteraciones=3))
    assert r.iteraciones <= 3 and r.terminacion == "iteraciones"
    assert "iteraciones" in condicion_de_terminacion_hc(r)


def test_la_tabla_trae_la_traza():
    r = ejecutar_hill_climbing(meseta())
    tabla = tabla_hill_climbing(r)
    assert len(tabla) == len(r.pasos) and len(tabla) > 1
    assert tabla["Mejor valor"].iloc[-1] == r.mejor_valor


def test_comparar_corridas_usa_semillas_consecutivas():
    problema = meseta()
    tabla, resumen = comparar_corridas_hc(problema, n=4)
    base = problema.parametros.semilla
    assert list(tabla["Semilla"]) == [base + i for i in range(4)]
    assert resumen["Mejor"] >= resumen["Peor"] if "Mejor" in resumen else True
    with pytest.raises(ValueError):
        comparar_corridas_hc(problema, n=0)


def test_validacion_de_parametros():
    assert validar_parametros_hc(ParametrosHC()) is None
    for malo in (ParametrosHC(max_laterales=-1), ParametrosHC(reinicios=-1),
                 ParametrosHC(max_iteraciones=0), ParametrosHC(paso_relativo=0)):
        assert isinstance(validar_parametros_hc(malo), str)


def test_evaluaciones_esperadas_son_una_cota_valida():
    problema = meseta()
    p = ParametrosHC(reinicios=3, max_laterales=2)
    assert ejecutar_hill_climbing(problema, p).evaluaciones <= evaluaciones_esperadas_hc(problema, p)
