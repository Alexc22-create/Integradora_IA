"""Pruebas de los modelos de datos compartidos."""
from integradora.datos.modelos import (
    Incidencia,
    ParametrosGA,
    ProblemaGrafo,
    ProblemaLaberinto,
    ResultadoCarga,
)


def test_parametros_por_defecto():
    assert ParametrosGA() == ParametrosGA(60, 120, 0.8, 0.1, 2, 42)


def test_resultado_carga_ok():
    error = Incidencia("error", "raíz", "Falta el campo 'tipo'.")
    sin_problema = ResultadoCarga(problema=None, incidencias=[error])
    assert sin_problema.ok is False

    advertencia = Incidencia("advertencia", "heuristica", "Heurística no admisible.")
    problema = ProblemaLaberinto(matriz=[[0, 0], [0, 0]])
    con_advertencia = ResultadoCarga(problema=problema, incidencias=[advertencia])
    assert con_advertencia.ok is True

    # Un problema presente no basta: un error de severidad "error" lo bloquea.
    con_error = ResultadoCarga(problema=problema, incidencias=[advertencia, error])
    assert con_error.ok is False


def test_costos_negativos():
    con_negativo = ProblemaGrafo({"A": {"B": -1.0}, "B": {}}, True, True, "grafo")
    assert con_negativo.tiene_costos_negativos is True

    sin_negativos = ProblemaGrafo({"A": {"B": 2.0}, "B": {}}, True, True, "grafo")
    assert sin_negativos.tiene_costos_negativos is False
