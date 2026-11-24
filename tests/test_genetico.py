"""Pruebas del algoritmo genético y de la comparación de corridas."""
import math
import time

import pandas as pd
import pyarrow as pa
import pytest

from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import ParametrosGA, ProblemaOptimizacion, ProblemaPaisaje
from integradora.optimizacion.expresiones import ErrorExpresion
from integradora.optimizacion.genetico import (
    FilaGeneracion,
    ResultadoGenetico,
    cambios_del_mejor,
    comparar_corridas,
    condicion_de_terminacion_genetico,
    ejecutar_genetico,
    evaluaciones_esperadas,
    generacion_de_convergencia,
    tabla_genetico,
    texto_de_individuo,
    validar_parametros,
)
from tests.utiles import problema_optimizacion

COLUMNAS = ["Semilla", "Mejor fitness", "Generaciones a converger", "Evaluaciones", "Tiempo (ms)"]


@pytest.fixture(scope="module")
def ejemplo() -> ProblemaOptimizacion:
    problema = cargar_ejemplo("optimizacion_funcion.json").problema
    assert isinstance(problema, ProblemaOptimizacion)
    return problema


@pytest.fixture(scope="module")
def corrida(ejemplo) -> ResultadoGenetico:
    return ejecutar_genetico(ejemplo)


def esfera(**parametros) -> ProblemaOptimizacion:
    return problema_optimizacion(
        "x**2 + y**2", {"x": (-5, 5), "y": (-5, 5)}, objetivo="min", **parametros
    )


# ---------------------------------------------------------------------------
# Las pruebas del brief
# ---------------------------------------------------------------------------

def test_determinista(ejemplo):
    primera, segunda = ejecutar_genetico(ejemplo, 7), ejecutar_genetico(ejemplo, 7)
    assert primera.mejor_individuo == segunda.mejor_individuo
    assert primera.generaciones == segunda.generaciones
    assert primera.poblacion_final == segunda.poblacion_final
    otra = ejecutar_genetico(ejemplo, 8)
    assert otra.generaciones != primera.generaciones  # la semilla importa


def test_converge(corrida):
    assert corrida.mejor_fitness >= 9.9
    assert corrida.factible is True
    assert corrida.mejor_individuo["x"] == pytest.approx(3, abs=0.5)
    assert corrida.mejor_individuo["y"] == pytest.approx(-1, abs=0.5)


def test_conteos(corrida):
    assert len(corrida.generaciones) == 121
    assert corrida.evaluaciones == 60 + 120 * 58
    assert len(corrida.poblacion_final) == 60


def test_minimizar_reporta_valor_real():
    resultado = ejecutar_genetico(esfera())
    assert 0.0 <= resultado.mejor_fitness <= 0.1
    assert all(fila.mejor_fitness >= 0 for fila in resultado.generaciones)  # nunca el negado


def test_restriccion_activa():
    problema = problema_optimizacion(
        "x + y", {"x": (-10, 10), "y": (-10, 10)}, restricciones=["x + y <= 4"]
    )
    resultado = ejecutar_genetico(problema)
    assert resultado.factible is True
    assert 3.9 <= resultado.mejor_fitness <= 4.0 + 1e-9


def test_restriccion_imposible():
    problema = problema_optimizacion("x", {"x": (0, 10)}, restricciones=["x >= 20"])
    resultado = ejecutar_genetico(problema)
    assert resultado.factible is False


def test_variable_entera():
    problema = problema_optimizacion(
        "-(n - 3.2)**2 + y", {"n": (1, 5, "entero"), "y": (0, 1)}
    )
    resultado = ejecutar_genetico(problema)
    individuos = [resultado.mejor_individuo, *resultado.poblacion_final]
    individuos += [fila.mejor_individuo for fila in resultado.generaciones]
    assert all(float(i["n"]).is_integer() and 1 <= i["n"] <= 5 for i in individuos)
    assert resultado.mejor_individuo["n"] == 3.0


def test_degenerados():
    constante = ejecutar_genetico(problema_optimizacion("x + y", {"x": (2, 2), "y": (0, 1)}))
    assert constante.mejor_individuo["x"] == 2.0
    assert all(i["x"] == 2.0 for i in constante.poblacion_final)

    minimo = ejecutar_genetico(
        esfera(poblacion=2, generaciones=1, elitismo=0)
    )
    assert len(minimo.generaciones) == 2 and minimo.evaluaciones == 2 + 1 * 2

    for funcion, rango in (("log(x)", (-5, -1)), ("1/x", (0, 0))):
        resultado = ejecutar_genetico(problema_optimizacion(funcion, {"x": rango}))
        assert resultado.factible is False  # nunca se pudo evaluar
        assert math.isnan(resultado.mejor_fitness)
        assert len(resultado.generaciones) == 121


def test_comparar_corridas(ejemplo):
    tabla, resumen = comparar_corridas(ejemplo)
    assert list(tabla.columns) == COLUMNAS
    assert len(tabla) == 10
    assert list(tabla["Semilla"]) == list(range(42, 52))
    assert resumen["mejor"] >= resumen["media"] >= resumen["peor"]
    assert set(resumen) == {"mejor", "peor", "media", "desviacion"}


# ---------------------------------------------------------------------------
# Forma del resultado y de la tabla por generación
# ---------------------------------------------------------------------------

def test_las_filas_son_consecutivas_y_acumulan_evaluaciones(corrida):
    assert [f.generacion for f in corrida.generaciones] == list(range(121))
    evaluaciones = [f.evaluaciones for f in corrida.generaciones]
    assert evaluaciones[0] == 60
    assert evaluaciones[1] - evaluaciones[0] == 58
    assert evaluaciones[-1] == corrida.evaluaciones
    assert all(isinstance(f, FilaGeneracion) for f in corrida.generaciones)


def test_con_elitismo_el_mejor_nunca_empeora(corrida):
    mejores = [f.mejor_fitness for f in corrida.generaciones]
    assert all(b >= a for a, b in zip(mejores, mejores[1:]))
    minimizar = [f.mejor_fitness for f in ejecutar_genetico(esfera()).generaciones]
    assert all(b <= a for a, b in zip(minimizar, minimizar[1:]))


def test_el_mejor_final_es_el_de_la_ultima_fila(corrida):
    ultima = corrida.generaciones[-1]
    assert corrida.mejor_fitness == ultima.mejor_fitness
    assert corrida.mejor_individuo == ultima.mejor_individuo


def test_el_fitness_medio_no_supera_al_mejor(corrida):
    assert all(f.fitness_medio <= f.mejor_fitness + 1e-12 for f in corrida.generaciones)


def test_nunca_se_sale_de_los_rangos(ejemplo, corrida):
    individuos = [*corrida.poblacion_final, *(f.mejor_individuo for f in corrida.generaciones)]
    for individuo in individuos:
        assert set(individuo) == {"x", "y"}
        assert all(-10 <= valor <= 10 for valor in individuo.values())


def test_la_semilla_por_omision_es_la_de_los_parametros(ejemplo, corrida):
    assert corrida.semilla == ejemplo.parametros.semilla == 42
    assert ejecutar_genetico(ejemplo, 42).generaciones == corrida.generaciones
    assert ejecutar_genetico(ejemplo, 5).semilla == 5


def test_tiempo_es_un_float_no_negativo(corrida):
    assert isinstance(corrida.tiempo_s, float) and corrida.tiempo_s >= 0


def test_sin_elitismo_tambien_funciona():
    resultado = ejecutar_genetico(esfera(elitismo=0, generaciones=30))
    assert resultado.evaluaciones == 60 + 30 * 60
    assert resultado.mejor_fitness < 5


def test_enteros_con_limites_decimales_se_quedan_dentro():
    problema = problema_optimizacion("n", {"n": (1.5, 4.5, "entero")}, generaciones=30)
    resultado = ejecutar_genetico(problema)
    valores = {i["n"] for i in resultado.poblacion_final}
    assert valores <= {2.0, 3.0, 4.0}
    assert resultado.mejor_individuo["n"] == 4.0


def test_las_evaluaciones_que_fallan_valen_el_peor_fitness():
    # log(x) no existe para x <= 0: esos individuos se descartan y el resto converge.
    resultado = ejecutar_genetico(problema_optimizacion("log(x)", {"x": (-5, 5)}))
    assert resultado.factible is True
    assert resultado.mejor_individuo["x"] > 4.5
    assert resultado.mejor_fitness == pytest.approx(math.log(resultado.mejor_individuo["x"]))
    assert not any(math.isnan(f.mejor_fitness) for f in resultado.generaciones[5:])


def test_una_restriccion_que_falla_tambien_descarta_al_individuo():
    problema = problema_optimizacion("x", {"x": (-5, 5)}, restricciones=["log(x) <= 1"])
    resultado = ejecutar_genetico(problema)
    assert resultado.factible is True
    assert 0 < resultado.mejor_individuo["x"] <= math.e + 1e-6


def test_el_fitness_medio_ignora_a_los_individuos_que_no_cumplen():
    # Con una restricción activa, los que la violan tienen valores altos que no deben
    # hacer parecer que la población "supera" al mejor.
    problema = problema_optimizacion(
        "x + y", {"x": (-10, 10), "y": (-10, 10)}, restricciones=["x + y <= 4"]
    )
    resultado = ejecutar_genetico(problema)
    assert all(f.fitness_medio <= f.mejor_fitness + 1e-9 for f in resultado.generaciones[1:])


def test_con_igualdad_sobre_enteros_hay_solucion_factible():
    problema = problema_optimizacion(
        "a * b", {"a": (0, 10, "entero"), "b": (0, 10, "entero")}, restricciones=["a + b == 10"]
    )
    resultado = ejecutar_genetico(problema)
    assert resultado.factible is True
    assert resultado.mejor_fitness == 25.0


# ---------------------------------------------------------------------------
# Entradas inválidas y rendimiento
# ---------------------------------------------------------------------------

def test_una_expresion_invalida_lanza_error_de_expresion():
    with pytest.raises(ErrorExpresion):
        ejecutar_genetico(problema_optimizacion("x +", {"x": (0, 1)}))
    with pytest.raises(ErrorExpresion):
        ejecutar_genetico(problema_optimizacion("z", {"x": (0, 1)}))


@pytest.mark.parametrize(
    "parametros",
    [
        {"poblacion": 1},
        {"generaciones": 0},
        {"elitismo": 60},
        {"elitismo": -1},
        {"prob_cruce": 1.5},
        {"prob_mutacion": -0.1},
    ],
)
def test_parametros_invalidos_lanzan_value_error_en_espanol(parametros):
    with pytest.raises(ValueError, match="[a-záéíóú]"):
        ejecutar_genetico(esfera(**parametros))


def test_el_ejemplo_tarda_poco(ejemplo):
    inicio = time.perf_counter()
    ejecutar_genetico(ejemplo)
    assert time.perf_counter() - inicio < 2.0


# ---------------------------------------------------------------------------
# Convergencia y comparación de corridas
# ---------------------------------------------------------------------------

def _resultado_con(mejores: list[float]) -> ResultadoGenetico:
    filas = [FilaGeneracion(i, m, m, {"x": 0.0}, 0) for i, m in enumerate(mejores)]
    return ResultadoGenetico({"x": 0.0}, mejores[-1], True, filas, [], 0, 0.0, 0)


def test_generacion_de_convergencia_es_la_primera_cercana_al_final():
    assert generacion_de_convergencia(_resultado_con([1, 5, 8.9, 9.0000001, 9.0000001, 9])) == 3
    assert generacion_de_convergencia(_resultado_con([1, 5, 9, 9.0000001, 9])) == 2
    assert generacion_de_convergencia(_resultado_con([4])) == 0
    assert generacion_de_convergencia(_resultado_con([9, 3, 9])) == 0  # sin elitismo puede bajar
    # la tolerancia es relativa: |final| grande admite más diferencia absoluta
    assert generacion_de_convergencia(_resultado_con([1e6 - 0.5, 1e6])) == 0
    assert generacion_de_convergencia(_resultado_con([1e6 - 5, 1e6])) == 1


def test_generacion_de_convergencia_sin_fitness_valido_es_la_ultima():
    nan = math.nan
    assert generacion_de_convergencia(_resultado_con([nan, nan, nan])) == 2


def test_comparar_corridas_usa_la_semilla_de_los_parametros(ejemplo):
    tabla, _ = comparar_corridas(ejemplo, 3)
    assert list(tabla["Semilla"]) == [42, 43, 44]
    individuales = [ejecutar_genetico(ejemplo, s) for s in (42, 43, 44)]
    assert list(tabla["Mejor fitness"]) == [r.mejor_fitness for r in individuales]
    assert list(tabla["Evaluaciones"]) == [r.evaluaciones for r in individuales]
    assert list(tabla["Generaciones a converger"]) == [
        generacion_de_convergencia(r) for r in individuales
    ]


def test_comparar_corridas_tipos_y_arrow(ejemplo):
    tabla, resumen = comparar_corridas(ejemplo, 3)
    assert [str(tipo) for tipo in tabla.dtypes] == [
        "int64", "float64", "int64", "int64", "float64"
    ]
    assert (tabla["Tiempo (ms)"] > 0).all()
    pa.Table.from_pandas(tabla)  # no debe lanzar
    assert all(isinstance(valor, float) for valor in resumen.values())


def test_comparar_corridas_resumen_numerico(ejemplo):
    tabla, resumen = comparar_corridas(ejemplo, 4)
    valores = list(tabla["Mejor fitness"])
    media = sum(valores) / 4
    assert resumen["mejor"] == max(valores) and resumen["peor"] == min(valores)
    assert resumen["media"] == pytest.approx(media)
    desviacion = math.sqrt(sum((v - media) ** 2 for v in valores) / 4)  # poblacional
    assert resumen["desviacion"] == pytest.approx(desviacion)


def test_comparar_corridas_al_minimizar_el_mejor_es_el_menor():
    _, resumen = comparar_corridas(esfera(generaciones=20), 4)
    assert resumen["mejor"] <= resumen["media"] <= resumen["peor"]


def test_comparar_una_sola_corrida_tiene_desviacion_cero(ejemplo):
    tabla, resumen = comparar_corridas(ejemplo, 1)
    assert len(tabla) == 1 and resumen["desviacion"] == 0.0
    assert resumen["mejor"] == resumen["peor"] == resumen["media"]


@pytest.mark.parametrize("n", [0, -3])
def test_comparar_cero_corridas_lanza_value_error(ejemplo, n):
    with pytest.raises(ValueError, match="corridas"):
        comparar_corridas(ejemplo, n)


def test_comparar_corridas_sin_fitness_valido_no_lanza():
    tabla, resumen = comparar_corridas(problema_optimizacion("log(x)", {"x": (-5, -1)}), 3)
    assert len(tabla) == 3 and tabla["Mejor fitness"].isna().all()
    assert all(math.isnan(valor) for valor in resumen.values())
    pa.Table.from_pandas(tabla)


def test_comparar_corridas_ignora_las_corridas_sin_valor_en_el_resumen(monkeypatch):
    # Si solo algunas corridas no se pueden evaluar, el resumen usa las demás.
    from integradora.optimizacion import genetico

    reales = genetico.ejecutar_genetico

    def alternando(problema, semilla=None):
        resultado = reales(problema, semilla)
        if semilla % 2:
            resultado.mejor_fitness = math.nan
        return resultado

    monkeypatch.setattr(genetico, "ejecutar_genetico", alternando)
    tabla, resumen = comparar_corridas(problema_optimizacion("x", {"x": (0, 1)}), 4)
    validos = [v for v in tabla["Mejor fitness"] if not math.isnan(v)]
    assert len(validos) == 2 and resumen["mejor"] == max(validos)
    assert resumen["media"] == pytest.approx(sum(validos) / 2)


def test_comparar_diez_corridas_tarda_poco(ejemplo):
    inicio = time.perf_counter()
    comparar_corridas(ejemplo)
    assert time.perf_counter() - inicio < 15.0


def test_el_resultado_es_un_dataframe(ejemplo):
    tabla, _ = comparar_corridas(ejemplo, 2)
    assert isinstance(tabla, pd.DataFrame)


# ---------------------------------------------------------------------------
# Paisaje discreto (manual §4.5) y tabla por generación (manual §8.2)
# ---------------------------------------------------------------------------

COLUMNAS_TABLA = [
    "Generación",
    "Mejor fitness",
    "Fitness promedio",
    "Tamaño de población",
    "Evaluaciones acumuladas",
    "Mejor individuo",
]


def paisaje_manual(objetivo: str = "max", **parametros) -> ProblemaPaisaje:
    """El paisaje del manual: pico local 9 en x=3 y máximo global 12 en x=8."""
    problema = ProblemaPaisaje(
        0.0, 10.0, 1.0, [1.0, 3.0, 7.0, 9.0, 6.0, 4.0, 5.0, 8.0, 12.0, 10.0, 7.0], objetivo
    )
    for nombre, valor in parametros.items():
        setattr(problema.parametros, nombre, valor)
    return problema


def test_paisaje_encuentra_el_maximo_global():
    resultado = ejecutar_genetico(paisaje_manual())
    assert resultado.mejor_fitness == 12.0
    assert resultado.mejor_individuo == {"x": 8.0}
    assert resultado.factible is True


def test_paisaje_minimizar():
    resultado = ejecutar_genetico(paisaje_manual("min"))
    assert resultado.mejor_fitness == 1.0
    assert resultado.mejor_individuo == {"x": 0.0}


def test_paisaje_conteos():
    problema = paisaje_manual(poblacion=12, generaciones=15, elitismo=3)
    resultado = ejecutar_genetico(problema)
    assert len(resultado.generaciones) == 16
    assert resultado.evaluaciones == 12 + 15 * (12 - 3)
    assert resultado.generaciones[-1].evaluaciones == resultado.evaluaciones
    assert [fila.poblacion for fila in resultado.generaciones] == [12] * 16
    assert len(resultado.poblacion_final) == 12
    assert resultado.semilla == 42
    assert ejecutar_genetico(problema, semilla=7).semilla == 7


def test_paisaje_individuos_en_el_dominio():
    problema = paisaje_manual(poblacion=30, generaciones=25, prob_mutacion=1.0)
    resultado = ejecutar_genetico(problema)
    dominio = {float(x) for x in range(11)}
    assert all(set(ind) == {"x"} and ind["x"] in dominio for ind in resultado.poblacion_final)
    assert all(fila.mejor_individuo["x"] in dominio for fila in resultado.generaciones)
    # el fitness de cada fila es el valor del paisaje en su mejor individuo
    valores = dict(zip(problema.estados, problema.valores))
    assert all(fila.mejor_fitness == valores[fila.mejor_individuo["x"]] for fila in resultado.generaciones)


def test_paisaje_es_determinista_y_respeta_la_semilla():
    problema = paisaje_manual()
    assert ejecutar_genetico(problema, 3).generaciones == ejecutar_genetico(problema, 3).generaciones
    distintos = {
        tuple(f.mejor_fitness for f in ejecutar_genetico(problema, semilla).generaciones)
        for semilla in range(10)
    }
    assert len(distintos) > 1


def test_paisaje_con_paso_decimal_devuelve_valores_de_x_del_dominio():
    problema = ProblemaPaisaje(0.0, 1.0, 0.25, [1.0, 5.0, 2.0, 9.0, 3.0])
    resultado = ejecutar_genetico(problema)
    assert resultado.mejor_individuo == {"x": 0.75} and resultado.mejor_fitness == 9.0
    assert all(ind["x"] in problema.estados for ind in resultado.poblacion_final)


@pytest.mark.parametrize("valores", [[4.0], [4.0, 9.0]])
def test_paisaje_diminuto_no_falla(valores):
    problema = ProblemaPaisaje(0.0, float(len(valores) - 1), 1.0, valores)
    resultado = ejecutar_genetico(problema)
    assert resultado.mejor_fitness == max(valores)
    assert len(resultado.generaciones) == 41


def test_paisaje_valores_negativos_y_repetidos():
    problema = ProblemaPaisaje(-2.0, 2.0, 1.0, [-5.0, -5.0, -1.0, -1.0, -3.0])
    resultado = ejecutar_genetico(problema)
    assert resultado.mejor_fitness == -1.0
    assert resultado.mejor_individuo["x"] in (0.0, 1.0)


def test_tabla_genetico_columnas(ejemplo):
    resultado = ejecutar_genetico(ejemplo)
    tabla = tabla_genetico(resultado)
    assert isinstance(tabla, pd.DataFrame)
    assert list(tabla.columns) == COLUMNAS_TABLA
    assert len(tabla) == len(resultado.generaciones)
    assert list(tabla["Generación"]) == list(range(len(resultado.generaciones)))
    assert list(tabla["Mejor fitness"]) == [f.mejor_fitness for f in resultado.generaciones]
    assert list(tabla["Fitness promedio"]) == [f.fitness_medio for f in resultado.generaciones]
    assert set(tabla["Tamaño de población"]) == {ejemplo.parametros.poblacion}
    assert list(tabla["Evaluaciones acumuladas"]) == [f.evaluaciones for f in resultado.generaciones]
    primera = resultado.generaciones[0].mejor_individuo
    assert tabla["Mejor individuo"].iloc[0] == ", ".join(
        f"{nombre} = {valor:g}" for nombre, valor in primera.items()
    )


def test_tabla_genetico_de_paisaje():
    tabla = tabla_genetico(ejecutar_genetico(paisaje_manual()))
    assert list(tabla.columns) == COLUMNAS_TABLA
    assert set(tabla["Tamaño de población"]) == {20}
    assert tabla["Mejor individuo"].iloc[-1] == "x = 8"
    assert tabla["Mejor fitness"].iloc[-1] == 12.0


def test_tabla_genetico_arrow(ejemplo):
    pa.Table.from_pandas(tabla_genetico(ejecutar_genetico(ejemplo)))
    pa.Table.from_pandas(tabla_genetico(ejecutar_genetico(paisaje_manual())))


def test_tabla_genetico_con_fitness_que_no_es_un_numero():
    nada = problema_optimizacion("1/x", {"x": (0, 0)})  # siempre divide entre cero
    tabla = tabla_genetico(ejecutar_genetico(nada))
    assert tabla["Mejor fitness"].isna().all()
    pa.Table.from_pandas(tabla)


def test_comparar_corridas_paisaje():
    tabla, resumen = comparar_corridas(paisaje_manual(), n=6)
    assert list(tabla.columns) == COLUMNAS
    assert list(tabla["Semilla"]) == list(range(42, 48))
    assert resumen["mejor"] == 12.0 and resumen["peor"] <= resumen["mejor"]
    assert set(resumen) == {"mejor", "peor", "media", "desviacion"}
    minimo, resumen_min = comparar_corridas(paisaje_manual("min"), n=3)
    assert resumen_min["mejor"] == 1.0 and len(minimo) == 3
    pa.Table.from_pandas(tabla)


def test_fila_generacion_trae_el_tamano_de_poblacion(ejemplo):
    resultado = ejecutar_genetico(ejemplo)
    assert all(fila.poblacion == ejemplo.parametros.poblacion for fila in resultado.generaciones)
    assert FilaGeneracion(0, 1.0, 1.0, {"x": 1.0}, 5).poblacion == 0  # valor por omisión


def test_parametros_invalidos_tambien_en_el_paisaje():
    with pytest.raises(ValueError, match="población"):
        ejecutar_genetico(paisaje_manual(poblacion=1))
    problema = paisaje_manual()
    problema.parametros = ParametrosGA(poblacion=20, generaciones=0)
    with pytest.raises(ValueError, match="generación"):
        ejecutar_genetico(problema)


# ---------------------------------------------------------------------------
# Lo que la pantalla necesita saber antes y después de correr
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "parametros, palabra",
    [
        (ParametrosGA(poblacion=1), "población"),
        (ParametrosGA(generaciones=0), "generación"),
        (ParametrosGA(poblacion=10, elitismo=10), "elitismo"),
        (ParametrosGA(elitismo=-1), "elitismo"),
        (ParametrosGA(prob_cruce=1.5), "prob_cruce"),
        (ParametrosGA(prob_mutacion=-0.1), "prob_mutacion"),
        (ParametrosGA(prob_mutacion=math.nan), "prob_mutacion"),
    ],
)
def test_validar_parametros_dice_lo_mismo_que_el_genetico(parametros, palabra):
    mensaje = validar_parametros(parametros)
    assert mensaje is not None and palabra in mensaje
    with pytest.raises(ValueError) as error:
        ejecutar_genetico(problema_con(parametros))
    assert str(error.value) == mensaje  # la pantalla bloquea con el mismo texto que daría la corrida


def test_validar_parametros_acepta_los_validos():
    assert validar_parametros(ParametrosGA()) is None
    assert validar_parametros(ParametrosGA(poblacion=2, elitismo=0, generaciones=1)) is None
    assert validar_parametros(ParametrosGA(prob_cruce=0, prob_mutacion=1)) is None


def problema_con(parametros: ParametrosGA) -> ProblemaOptimizacion:
    return problema_optimizacion(
        "x**2", {"x": (-5, 5)}, objetivo="min",
        poblacion=parametros.poblacion, generaciones=parametros.generaciones,
        prob_cruce=parametros.prob_cruce, prob_mutacion=parametros.prob_mutacion,
        elitismo=parametros.elitismo, semilla=parametros.semilla,
    )


@pytest.mark.parametrize(
    "parametros",
    [
        ParametrosGA(),
        ParametrosGA(poblacion=10, generaciones=3, elitismo=0),
        ParametrosGA(poblacion=7, generaciones=5, elitismo=6),
    ],
)
def test_evaluaciones_esperadas_son_las_de_la_corrida(parametros):
    assert evaluaciones_esperadas(parametros) == ejecutar_genetico(problema_con(parametros)).evaluaciones


def test_texto_de_individuo_usa_el_formato_de_la_tabla(corrida):
    assert texto_de_individuo({"x": 8.0, "y": 3.5}) == "x = 8, y = 3.5"
    assert texto_de_individuo({}) == ""
    assert tabla_genetico(corrida)["Mejor individuo"].iloc[-1] == texto_de_individuo(corrida.mejor_individuo)


def test_cambios_del_mejor_empieza_en_la_generacion_cero_y_solo_registra_cambios(corrida):
    tabla = cambios_del_mejor(corrida)
    assert list(tabla.columns) == ["Generación", "Mejor fitness", "Mejor individuo"]
    generaciones = list(tabla["Generación"])
    assert generaciones[0] == 0
    assert generaciones == sorted(set(generaciones))  # crecen, sin repetirse
    assert len(tabla) < len(corrida.generaciones)  # no es la tabla completa
    fitness = list(tabla["Mejor fitness"])
    assert all(a != b for a, b in zip(fitness, fitness[1:]))  # cada fila cambia respecto de la anterior
    # Con elitismo el mejor nunca empeora: la última fila es el mejor final.
    assert fitness[-1] == corrida.mejor_fitness
    completa = tabla_genetico(corrida).set_index("Generación")
    for _, fila in tabla.iterrows():
        assert fila["Mejor individuo"] == completa.loc[fila["Generación"], "Mejor individuo"]
    pa.Table.from_pandas(tabla)  # se puede mostrar en Streamlit


def test_cambios_del_mejor_con_una_funcion_constante_es_una_sola_fila():
    constante = problema_optimizacion("5", {"x": (0, 1)}, poblacion=10, generaciones=4)
    assert list(cambios_del_mejor(ejecutar_genetico(constante))["Generación"]) == [0]


def test_cambios_del_mejor_sin_valor_no_se_confunde_con_un_cambio():
    imposible = problema_optimizacion("1 / (x - x)", {"x": (-1, 1)}, poblacion=6, generaciones=3)
    resultado = ejecutar_genetico(imposible)
    assert math.isnan(resultado.mejor_fitness)
    assert len(cambios_del_mejor(resultado)) == 1  # nan, nan, nan... no son cambios


def test_condicion_de_terminacion_dice_el_limite_y_cuando_convergio(corrida):
    texto = condicion_de_terminacion_genetico(corrida)
    ultima = corrida.generaciones[-1].generacion
    assert f"Límite de generaciones ({ultima} completadas)" in texto
    convergencia = generacion_de_convergencia(corrida)
    assert convergencia < ultima  # el ejemplo converge mucho antes de agotar las generaciones
    assert f"Convergencia: el mejor valor no cambió después de la generación {convergencia}" in texto
    assert "restricciones" not in texto  # el mejor es factible


def test_condicion_de_terminacion_si_aun_cambiaba_al_final():
    dificil = problema_optimizacion(
        "sin(50 * x) + x", {"x": (0, 100)}, poblacion=4, generaciones=1, elitismo=0, semilla=3
    )
    resultado = ejecutar_genetico(dificil)
    assert generacion_de_convergencia(resultado) == 1
    assert "aún cambiaba en la última generación" in condicion_de_terminacion_genetico(resultado)


def test_condicion_de_terminacion_avisa_si_no_cumple_las_restricciones():
    imposible = problema_optimizacion(
        "x", {"x": (0, 1)}, restricciones=["x >= 5"], poblacion=10, generaciones=5
    )
    resultado = ejecutar_genetico(imposible)
    assert resultado.factible is False
    assert "no cumple todas las restricciones" in condicion_de_terminacion_genetico(resultado)


def test_condicion_de_terminacion_si_nada_se_pudo_evaluar():
    imposible = problema_optimizacion("1 / (x - x)", {"x": (-1, 1)}, poblacion=6, generaciones=3)
    texto = condicion_de_terminacion_genetico(ejecutar_genetico(imposible))
    assert "Ningún individuo se pudo evaluar" in texto
    assert "Convergencia" not in texto  # sin valores no hay nada que haya convergido
