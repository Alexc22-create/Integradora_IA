"""Pruebas de Hill Climbing (máximo/mínimo, laterales y reinicios aleatorios)."""
import pandas as pd
import pyarrow as pa
import pytest

from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import ProblemaPaisaje
from integradora.optimizacion.hill_climbing import (
    FilaHC,
    ParametrosHC,
    ResultadoHC,
    ejecutar_hc_grafo,
    ejecutar_hc_paisaje,
    tabla_hc,
)
from tests.utiles import problema_grafo

COLUMNAS = [
    "Paso",
    "Reinicio",
    "Estado",
    "Vecinos evaluados",
    "Movimiento elegido",
    "Tipo de movimiento",
    "Valor actual",
    "Mejor valor conocido",
]

SIN_REINICIOS = ParametrosHC(max_reinicios=0)


def tipos(resultado: ResultadoHC) -> list[str]:
    return [fila.tipo for fila in resultado.filas]


def paisaje_manual(objetivo: str = "max") -> ProblemaPaisaje:
    """El paisaje del manual §4.5: pico local 9 en x=3 y máximo global 12 en x=8."""
    return ProblemaPaisaje(
        0.0, 10.0, 1.0, [1.0, 3.0, 7.0, 9.0, 6.0, 4.0, 5.0, 8.0, 12.0, 10.0, 7.0], objetivo
    )


# ---------------------------------------------------------------------------
# Grafo: máximo, mínimo, laterales
# ---------------------------------------------------------------------------

def test_maximizar_sube_por_la_mejor_arista():
    problema = problema_grafo({"A": {"B": 1, "C": 3}, "B": {}, "C": {"D": 5}, "D": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, SIN_REINICIOS)
    assert resultado.algoritmo == "Hill Climbing" and resultado.modo == "max"
    assert tipos(resultado) == ["movimiento inicial", "mejora", "óptimo local"]
    assert resultado.ruta == ["A", "C", "D"]
    assert (resultado.mejor_estado, resultado.mejor_valor) == ("D", 5.0)
    assert resultado.orden_visita == ["A", "C", "D"]
    assert resultado.condicion_terminacion == "óptimo local sin reinicios disponibles"
    assert resultado.reinicios == 0 and resultado.iteraciones == 3
    assert resultado.objetivo_alcanzado is None
    primera = resultado.filas[0]
    assert primera.estado == "A" and primera.movimiento == "C"
    assert primera.vecinos_evaluados == [("B", 1.0), ("C", 3.0)]
    assert primera.valor_actual is None and primera.mejor_valor == 3.0


def test_minimizar_baja():
    problema = problema_grafo({"A": {"B": 5, "C": 3}, "B": {}, "C": {"D": 1, "E": 2}, "D": {}, "E": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(modo="min", max_reinicios=0))
    assert resultado.modo == "min"
    assert tipos(resultado) == ["movimiento inicial", "mejora", "óptimo local"]
    assert resultado.ruta == ["A", "C", "D"]
    assert (resultado.mejor_estado, resultado.mejor_valor) == ("D", 1.0)
    assert resultado.optimo_global == 1.0


def test_empate_toma_el_primero_en_el_orden_del_json():
    problema = problema_grafo({"A": {"B": 4, "C": 4}, "B": {}, "C": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, SIN_REINICIOS)
    assert resultado.filas[0].movimiento == "B"


def test_lateral_permitido_y_prohibido():
    problema = problema_grafo({"A": {"B": 2}, "B": {"C": 2}, "C": {"D": 5}, "D": {}})
    con = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(laterales=True, max_reinicios=0))
    assert tipos(con) == ["movimiento inicial", "lateral", "mejora", "óptimo local"]
    assert con.ruta == ["A", "B", "C", "D"] and con.mejor_valor == 5.0

    sin = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(laterales=False, max_reinicios=0))
    assert tipos(sin) == ["movimiento inicial", "óptimo local"]
    assert sin.ruta == ["A", "B"] and sin.mejor_valor == 2.0
    assert sin.condicion_terminacion == "óptimo local sin reinicios disponibles"


def test_max_laterales_corta_la_meseta():
    problema = problema_grafo({"A": {"B": 2}, "B": {"A": 2}}, dirigido=False)
    resultado = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(max_laterales=3, max_reinicios=0))
    assert tipos(resultado) == ["movimiento inicial"] + ["lateral"] * 3 + ["óptimo local"]
    assert resultado.condicion_terminacion == "meseta (laterales agotados)"
    assert resultado.iteraciones == 5
    sin_tope = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(max_laterales=0, max_reinicios=0))
    assert tipos(sin_tope) == ["movimiento inicial", "óptimo local"]


def test_los_laterales_seguidos_se_cuentan_desde_la_ultima_mejora():
    # meseta, mejora, otra meseta: cada meseta puede usar sus 2 laterales
    problema = problema_grafo(
        {"A": {"B": 2}, "B": {"C": 2}, "C": {"D": 2}, "D": {"E": 3}, "E": {"F": 3}, "F": {"G": 3}, "G": {}}
    )
    resultado = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(max_laterales=2, max_reinicios=0))
    assert tipos(resultado) == [
        "movimiento inicial", "lateral", "lateral", "mejora", "lateral", "lateral", "óptimo local",
    ]
    assert resultado.ruta == ["A", "B", "C", "D", "E", "F", "G"]


def test_no_confunde_con_costo_acumulado():
    problema = problema_grafo({"A": {"B": 2}, "B": {"C": 5}, "C": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, SIN_REINICIOS)
    segunda = resultado.filas[1]
    assert segunda.estado == "B"
    assert segunda.vecinos_evaluados == [("C", 5.0)]  # la evaluación de B→C, no 2 + 5
    assert segunda.valor_actual == 2.0
    assert segunda.mejor_valor == 5.0 and resultado.mejor_valor == 5.0


def test_ejemplo_de_notas_sube_a_f():
    problema = cargar_ejemplo("grafo_costos_notas.json").problema
    sin = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(laterales=False, max_reinicios=0))
    assert sin.ruta == ["A", "C", "F"] and sin.mejor_valor == 6.0
    assert tipos(sin) == ["movimiento inicial", "mejora", "óptimo local"]

    con = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(max_reinicios=0))
    assert tipos(con).count("lateral") == 5  # rebota C↔F hasta agotar los laterales
    assert con.condicion_terminacion == "meseta (laterales agotados)"
    assert con.mejor_valor == 6.0 and con.mejor_estado == "F"
    assert con.ruta == ["A", "C", "F", "C", "F", "C", "F", "C"]


# ---------------------------------------------------------------------------
# Grafo: reinicios, objetivo, límites
# ---------------------------------------------------------------------------

def test_optimo_local_reinicia_y_cuenta():
    problema = problema_grafo({"A": {"B": 1}, "B": {}, "C": {"D": 1}, "D": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(max_reinicios=2))
    assert resultado.reinicios == 2
    assert tipos(resultado).count("reinicio") == 2
    assert resultado.condicion_terminacion == "reinicios agotados"
    assert max(fila.reinicio for fila in resultado.filas) == 2
    assert [fila.reinicio for fila in resultado.filas] == sorted(fila.reinicio for fila in resultado.filas)
    for indice, fila in enumerate(resultado.filas):
        if fila.tipo == "reinicio":  # marca el salto y empieza una corrida nueva
            anterior = resultado.filas[indice - 1]
            assert anterior.tipo == "óptimo local" and fila.estado != anterior.estado
            assert fila.movimiento is None and fila.valor_actual is None
        if fila.tipo == "movimiento inicial":
            assert fila.valor_actual is None


def test_reiniciar_no_cuenta_como_iteracion():
    problema = problema_grafo({"A": {}, "B": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(max_reinicios=1))
    assert tipos(resultado) == ["óptimo local", "reinicio", "óptimo local"]
    assert resultado.iteraciones == 2 and resultado.reinicios == 1
    assert resultado.orden_visita == ["A", "B"]
    assert resultado.condicion_terminacion == "reinicios agotados"


def test_determinista_con_semilla():
    adyacencia = {f"n{i}": {f"n{i + 1}": float(i % 3)} for i in range(30)}
    adyacencia["n30"] = {}
    problema = problema_grafo(adyacencia)
    parametros = ParametrosHC(max_reinicios=6, semilla=7)
    primero = ejecutar_hc_grafo(problema, "n0", None, parametros)
    segundo = ejecutar_hc_grafo(problema, "n0", None, parametros)
    assert primero.filas == segundo.filas and primero.orden_visita == segundo.orden_visita
    assert primero.semilla == 7
    visitas = {
        tuple(ejecutar_hc_grafo(problema, "n0", None, ParametrosHC(max_reinicios=6, semilla=s)).orden_visita)
        for s in range(8)
    }
    assert len(visitas) > 1  # la semilla sí cambia los reinicios


def test_la_ruta_es_la_de_la_corrida_con_el_mejor_valor():
    # La primera corrida (A) llega a 2; el reinicio en cualquier otro nodo llega a 9 o 1
    problema = problema_grafo({"A": {"B": 2}, "B": {}, "C": {"D": 9}, "D": {}, "E": {"F": 1}, "F": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, ParametrosHC(max_reinicios=40, max_iteraciones=1000))
    assert resultado.mejor_valor == 9.0
    assert resultado.ruta == ["C", "D"] and resultado.mejor_estado == "D"
    assert resultado.optimo_global == 9.0


def test_objetivo_alcanzado_termina():
    problema = problema_grafo({"A": {"B": 1}, "B": {"C": 2}, "C": {"D": 3}, "D": {}})
    resultado = ejecutar_hc_grafo(problema, "A", "C", ParametrosHC())
    assert tipos(resultado) == ["movimiento inicial", "mejora", "fin"]
    assert resultado.condicion_terminacion == "objetivo alcanzado"
    assert resultado.objetivo_alcanzado is True
    assert resultado.ruta == ["A", "B", "C"]
    assert resultado.filas[-1].estado == "C" and resultado.filas[-1].vecinos_evaluados == []
    inmediato = ejecutar_hc_grafo(problema, "C", "C", ParametrosHC())
    assert tipos(inmediato) == ["fin"] and inmediato.iteraciones == 0
    assert inmediato.objetivo_alcanzado is True


def test_objetivo_no_alcanzado_se_informa():
    problema = problema_grafo({"A": {"B": 1}, "B": {}, "C": {}})
    resultado = ejecutar_hc_grafo(problema, "A", "C", SIN_REINICIOS)
    assert resultado.objetivo_alcanzado is False
    assert resultado.condicion_terminacion == "óptimo local sin reinicios disponibles"


def test_sin_vecinos_es_optimo_local():
    resultado = ejecutar_hc_grafo(problema_grafo({"A": {}}), "A", None, ParametrosHC(max_reinicios=5))
    assert tipos(resultado) == ["óptimo local"]
    assert resultado.mejor_valor is None and resultado.mejor_estado is None
    assert resultado.ruta == ["A"] and resultado.reinicios == 0
    # con un solo nodo no hay a dónde reiniciar, aunque queden reinicios
    assert resultado.condicion_terminacion == "óptimo local sin reinicios disponibles"
    assert any("reiniciar" in nota for nota in resultado.notas)


def test_limite_de_iteraciones():
    problema = problema_grafo({"A": {"B": 2}, "B": {"A": 2}}, dirigido=False)
    parametros = ParametrosHC(max_laterales=1000, max_iteraciones=7, max_reinicios=0)
    resultado = ejecutar_hc_grafo(problema, "A", None, parametros)
    assert resultado.iteraciones == 7
    assert resultado.condicion_terminacion == "límite de iteraciones"
    assert tipos(resultado)[-1] == "fin" and tipos(resultado).count("fin") == 1


def test_resultado_trae_los_datos_para_comparar():
    problema = problema_grafo({"A": {"B": 1, "C": 3}, "B": {}, "C": {"D": 5}, "D": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, SIN_REINICIOS)
    assert resultado.evaluaciones == 3  # vecinos evaluados: 2 en A, 1 en C y 0 en D
    assert resultado.tiempo_s > 0
    assert resultado.semilla == 42
    assert [fila.paso for fila in resultado.filas] == [1, 2, 3]
    assert resultado.optimo_global == 5.0
    assert resultado.notas and all(isinstance(nota, str) for nota in resultado.notas)


# ---------------------------------------------------------------------------
# Paisaje discreto
# ---------------------------------------------------------------------------

def test_paisaje_sube_al_pico_local():
    resultado = ejecutar_hc_paisaje(paisaje_manual(), 0.0, SIN_REINICIOS)
    assert resultado.ruta == [0.0, 1.0, 2.0, 3.0]
    assert (resultado.mejor_estado, resultado.mejor_valor) == (3.0, 9.0)
    assert tipos(resultado) == ["mejora", "mejora", "mejora", "óptimo local"]
    assert resultado.condicion_terminacion == "óptimo local sin reinicios disponibles"
    assert resultado.optimo_global == 12.0
    assert resultado.objetivo_alcanzado is None
    primera = resultado.filas[0]
    assert primera.estado == 0.0 and primera.valor_actual == 1.0  # parte del valor del inicio
    assert primera.vecinos_evaluados == [(1.0, 3.0)] and primera.movimiento == 1.0


def test_paisaje_con_reinicios_puede_llegar_al_global():
    resultado = ejecutar_hc_paisaje(
        paisaje_manual(), 0.0, ParametrosHC(max_reinicios=30, max_iteraciones=1000)
    )
    assert resultado.mejor_valor == 12.0 and resultado.mejor_estado == 8.0
    assert resultado.reinicios == 30
    assert resultado.optimo_global == 12.0
    assert resultado.ruta[-1] == 8.0


def test_paisaje_minimizar():
    resultado = ejecutar_hc_paisaje(paisaje_manual(), 8.0, ParametrosHC(modo="min", max_reinicios=0))
    assert resultado.ruta == [8.0, 7.0, 6.0, 5.0]
    assert (resultado.mejor_estado, resultado.mejor_valor) == (5.0, 4.0)
    assert resultado.optimo_global == 1.0


def test_paisaje_lateral_en_una_meseta():
    problema = ProblemaPaisaje(0.0, 2.0, 1.0, [5.0, 5.0, 9.0])
    con = ejecutar_hc_paisaje(problema, 0.0, ParametrosHC(max_reinicios=0))
    assert tipos(con) == ["lateral", "mejora", "óptimo local"]
    assert con.ruta == [0.0, 1.0, 2.0] and con.mejor_valor == 9.0
    sin = ejecutar_hc_paisaje(problema, 0.0, ParametrosHC(laterales=False, max_reinicios=0))
    assert tipos(sin) == ["óptimo local"]
    assert (sin.mejor_estado, sin.mejor_valor) == (0.0, 5.0)  # el valor del inicio cuenta


def test_paisaje_con_paso_decimal_y_bordes():
    problema = ProblemaPaisaje(0.0, 1.0, 0.25, [1.0, 2.0, 3.0, 4.0, 5.0])
    resultado = ejecutar_hc_paisaje(problema, 1.0, ParametrosHC(modo="min", max_reinicios=0))
    assert resultado.ruta == [1.0, 0.75, 0.5, 0.25, 0.0]  # en el borde solo hay un vecino
    assert resultado.mejor_valor == 1.0
    unico = ejecutar_hc_paisaje(ProblemaPaisaje(2.0, 2.0, 1.0, [3.0]), 2.0, ParametrosHC())
    assert tipos(unico) == ["óptimo local"] and unico.mejor_valor == 3.0
    assert unico.ruta == [2.0] and unico.reinicios == 0


def test_paisaje_inicio_none_es_aleatorio_pero_determinista():
    primero = ejecutar_hc_paisaje(paisaje_manual(), None, ParametrosHC(max_reinicios=0, semilla=3))
    segundo = ejecutar_hc_paisaje(paisaje_manual(), None, ParametrosHC(max_reinicios=0, semilla=3))
    assert primero.filas == segundo.filas
    assert primero.ruta[0] in paisaje_manual().estados
    inicios = {
        ejecutar_hc_paisaje(paisaje_manual(), None, ParametrosHC(max_reinicios=0, semilla=s)).ruta[0]
        for s in range(20)
    }
    assert len(inicios) > 1
    assert any("aleatorio" in nota for nota in primero.notas)


def test_paisaje_cuenta_las_evaluaciones_de_cada_valor():
    resultado = ejecutar_hc_paisaje(paisaje_manual(), 0.0, SIN_REINICIOS)
    # valor del inicio (1) + vecinos de x0 (1) + de x1 (2) + de x2 (2) + de x3 (2)
    assert resultado.evaluaciones == 8


# ---------------------------------------------------------------------------
# Tabla del manual §8.2
# ---------------------------------------------------------------------------

def test_tabla_columnas_del_manual():
    problema = problema_grafo({"A": {"B": 1, "C": 3}, "B": {}, "C": {"D": 5}, "D": {}})
    resultado = ejecutar_hc_grafo(problema, "A", None, SIN_REINICIOS)
    tabla = tabla_hc(resultado)
    assert isinstance(tabla, pd.DataFrame)
    assert list(tabla.columns) == COLUMNAS
    assert len(tabla) == len(resultado.filas) == 3
    assert tabla.iloc[0].to_dict() == {
        "Paso": 1,
        "Reinicio": 0,
        "Estado": "A",
        "Vecinos evaluados": "B (1), C (3)",
        "Movimiento elegido": "A → C",
        "Tipo de movimiento": "movimiento inicial",
        "Valor actual": "—",
        "Mejor valor conocido": "3",
    }
    ultima = tabla.iloc[2]
    assert ultima["Vecinos evaluados"] == "—" and ultima["Movimiento elegido"] == "—"
    assert ultima["Tipo de movimiento"] == "óptimo local" and ultima["Valor actual"] == "5"
    pa.Table.from_pandas(tabla)  # Streamlit convierte con Arrow: nada de columnas mixtas


def test_tabla_de_paisaje_y_de_un_resultado_sin_mejor_valor():
    tabla = tabla_hc(ejecutar_hc_paisaje(paisaje_manual(), 0.0, SIN_REINICIOS))
    assert list(tabla.columns) == COLUMNAS
    assert tabla.iloc[0]["Estado"] == "0" and tabla.iloc[0]["Movimiento elegido"] == "0 → 1"
    assert tabla.iloc[0]["Vecinos evaluados"] == "1 (3)"
    vacia = tabla_hc(ejecutar_hc_grafo(problema_grafo({"A": {}}), "A", None, ParametrosHC()))
    assert vacia.iloc[0]["Mejor valor conocido"] == "—"
    pa.Table.from_pandas(vacia)


def test_filahc_es_un_dato_simple():
    fila = FilaHC(1, 0, "A", [("B", 1.0)], "B", "movimiento inicial", None, 1.0)
    assert fila == FilaHC(1, 0, "A", [("B", 1.0)], "B", "movimiento inicial", None, 1.0)


# ---------------------------------------------------------------------------
# Entradas inválidas
# ---------------------------------------------------------------------------

def test_entrada_invalida():
    problema = problema_grafo({"A": {"B": 1}, "B": {}})
    with pytest.raises(ValueError, match='"Z"'):
        ejecutar_hc_grafo(problema, "Z", None, ParametrosHC())
    with pytest.raises(ValueError, match='"Q"'):
        ejecutar_hc_grafo(problema, "A", "Q", ParametrosHC())
    with pytest.raises(ValueError, match="inicial"):
        ejecutar_hc_paisaje(paisaje_manual(), 99.0, ParametrosHC())
    with pytest.raises(ValueError, match="inicial"):
        ejecutar_hc_paisaje(paisaje_manual(), 0.5, ParametrosHC())  # no es un estado del dominio
    with pytest.raises(ValueError, match="inicial"):
        ejecutar_hc_paisaje(paisaje_manual(), float("nan"), ParametrosHC())


@pytest.mark.parametrize(
    "parametros, texto",
    [
        (ParametrosHC(modo="medio"), "modo"),
        (ParametrosHC(max_laterales=-1), "laterales"),
        (ParametrosHC(max_reinicios=-1), "reinicios"),
        (ParametrosHC(max_iteraciones=0), "iteraciones"),
        (ParametrosHC(max_iteraciones=True), "iteraciones"),
        (ParametrosHC(max_reinicios=2.5), "reinicios"),
        (ParametrosHC(semilla="x"), "semilla"),
        (ParametrosHC(laterales="si"), "laterales"),
    ],
)
def test_parametros_invalidos_dan_un_error_en_espanol(parametros, texto):
    problema = problema_grafo({"A": {"B": 1}, "B": {}})
    with pytest.raises(ValueError, match=texto):
        ejecutar_hc_grafo(problema, "A", None, parametros)
    with pytest.raises(ValueError, match=texto):
        ejecutar_hc_paisaje(paisaje_manual(), 0.0, parametros)


def test_grafo_sin_nodos_es_un_error():
    with pytest.raises(ValueError, match="nodo"):
        ejecutar_hc_grafo(problema_grafo({}), "A", None, ParametrosHC())


def test_los_parametros_por_omision_son_los_del_plan():
    por_omision = ParametrosHC()
    assert (por_omision.modo, por_omision.laterales, por_omision.max_laterales) == ("max", True, 5)
    assert (por_omision.max_reinicios, por_omision.max_iteraciones, por_omision.semilla) == (5, 100, 42)
    problema = problema_grafo({"A": {"B": 1}, "B": {}})
    assert ejecutar_hc_grafo(problema, "A", None).semilla == 42  # parametros es opcional
