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


def test_paisaje_estados_y_n():
    from integradora.datos.modelos import ProblemaPaisaje

    problema = ProblemaPaisaje(0.0, 1.0, 0.25, [1, 2, 3, 4, 5])
    assert problema.estados == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert problema.n == 5 and problema.objetivo == "max"
    assert problema.parametros.poblacion == 20 and problema.parametros.generaciones == 40
    decimal = ProblemaPaisaje(0.0, 0.3, 0.1, [1, 2, 3, 4])
    assert decimal.estados == [0.0, 0.1, 0.2, 0.3]  # sin 0.30000000000000004


def test_paisaje_con_paso_diminuto_no_junta_estados():
    from integradora.datos.modelos import ProblemaPaisaje

    problema = ProblemaPaisaje(0.0, 4e-300, 1e-300, [1, 2, 3, 4, 5])
    estados = problema.estados
    assert len(set(estados)) == 5 and estados == sorted(estados)
    grande = ProblemaPaisaje(1e6, 1e6 + 2, 1.0, [1, 2, 3])
    assert grande.estados == [1e6, 1e6 + 1, 1e6 + 2]


def test_es_simetrico():
    simetrico = ProblemaGrafo({"A": {"B": 2.0}, "B": {"A": 2.0}}, False, True, "grafo")
    assert simetrico.es_simetrico
    assert not ProblemaGrafo({"A": {"B": 2.0}, "B": {}}, True, True, "grafo").es_simetrico
    assert not ProblemaGrafo({"A": {"B": 2.0}, "B": {"A": 3.0}}, True, True, "grafo").es_simetrico
    assert ProblemaGrafo({}, False, False, "grafo").es_simetrico


def test_con_direccion_no_dirigido_agrega_inversas_sin_mutar():
    original = ProblemaGrafo(
        {"A": {"B": 2.0, "C": 5.0}, "B": {}, "C": {"A": 9.0}}, True, True, "grafo",
        heuristica=None, direccion_declarada=False,
    )
    copia = original.con_direccion(False)
    assert copia.dirigido is False and copia.direccion_declarada is True
    assert copia.adyacencia == {"A": {"B": 2.0, "C": 5.0}, "B": {"A": 2.0}, "C": {"A": 9.0}}  # respeta C→A=9
    assert copia.tipo == "arbol"  # A–B y A–C: 3 nodos, 2 aristas, conexo
    assert original.adyacencia == {"A": {"B": 2.0, "C": 5.0}, "B": {}, "C": {"A": 9.0}}
    assert original.dirigido is True and original.direccion_declarada is False


def test_con_direccion_dirigido_conserva_la_adyacencia():
    original = ProblemaGrafo({"A": {"B": 1.0}, "B": {"A": 1.0}}, False, False, "grafo")
    copia = original.con_direccion(True)
    assert copia.dirigido is True and copia.direccion_declarada is True
    assert copia.adyacencia == original.adyacencia
    copia.adyacencia["A"]["B"] = 99.0
    assert original.adyacencia["A"]["B"] == 1.0  # copia profunda


def test_con_direccion_recalcula_si_es_arbol():
    arbol_dirigido = ProblemaGrafo({"A": {"B": 1.0, "C": 1.0}, "B": {}, "C": {}}, True, False, "arbol")
    assert arbol_dirigido.con_direccion(False).tipo == "arbol"
    con_ciclo = ProblemaGrafo({"A": {"B": 1.0}, "B": {"C": 1.0}, "C": {"A": 1.0}}, True, False, "grafo")
    assert con_ciclo.con_direccion(False).tipo == "grafo"
