"""Pruebas del validador: reglas sobre el JSON crudo, el problema y la selección."""
import json
import random

import pytest

from integradora.datos.cargador import cargar_ejemplo, cargar_texto
from integradora.datos.modelos import (
    Incidencia,
    ParametrosGA,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    Variable,
)
from integradora.datos.validador import (
    MAX_ARISTAS,
    MAX_BYTES,
    MAX_EVALUACIONES,
    MAX_NODOS,
    MAX_RESTRICCIONES,
    MAX_VARIABLES,
    _nombres_de_nodos,
    _vecinos_duplicados,
    detectar_formato,
    validar_crudo,
    validar_problema,
    validar_seleccion,
)


def _errores(resultado):
    return [i for i in resultado.incidencias if i.severidad == "error"]


def _advertencias(resultado):
    return [i for i in resultado.incidencias if i.severidad == "advertencia"]


def _sin_error_inesperado(incidencias):
    """La red de seguridad (del cargador o del validador) no debe haberse activado."""
    return not any("inesperado" in i.mensaje for i in incidencias)


def _un_error(texto, palabra):
    """Carga ``texto``, exige un único error y devuelve su mensaje."""
    resultado = cargar_texto(texto)
    assert resultado.ok is False
    assert resultado.problema is None
    errores = _errores(resultado)
    assert len(errores) == 1
    assert palabra in errores[0].mensaje.lower()
    assert _sin_error_inesperado(resultado.incidencias)
    return errores[0].mensaje


def test_constantes():
    assert MAX_BYTES == 5 * 1024 * 1024
    assert MAX_NODOS == 2000
    assert MAX_ARISTAS == 20_000
    assert MAX_VARIABLES == 10
    assert MAX_RESTRICCIONES == 100
    assert MAX_EVALUACIONES == 1_000_000


# ---------------------------------------------------------------------------
# Formato del grafo
# ---------------------------------------------------------------------------

def test_valores_mezclados_nombran_el_nodo_que_no_encaja():
    mensaje = _un_error('{"A":["B"],"B":{"A":1}}', "formato")
    assert '"B"' in mensaje
    assert '"A"' in mensaje  # el nodo de referencia

    # Varios nodos fuera de formato: se nombran todos.
    varios = _un_error('{"A":["B"],"B":{"A":1},"C":{"A":2}}', "formato")
    assert '"B"' in varios and '"C"' in varios

    # También dentro del campo "grafo" del formato extendido.
    extendido = _un_error('{"grafo":{"A":{"B":1},"B":["A"]},"inicio":"A"}', "formato")
    assert '"B"' in extendido


def test_objeto_vacio_es_error():
    _un_error("{}", "vacío")
    _un_error('{"tipo": "grafo", "grafo": {}}', "grafo")


@pytest.mark.parametrize("texto", ['{"A":{"B":"2"}}', '{"A":{"B":true}}', '{"A":{"B":null}}'])
def test_costos_invalidos_son_error(texto):
    _un_error(texto, "costo")


def test_costo_negativo_es_advertencia():
    resultado = cargar_texto('{"A":{"B":-1},"B":{}}')
    assert resultado.ok is True
    assert resultado.problema.tiene_costos_negativos
    assert len(resultado.incidencias) == 1
    advertencia = resultado.incidencias[0]
    assert advertencia.severidad == "advertencia"
    assert "negativo" in advertencia.mensaje
    assert '"A"' in advertencia.mensaje and '"B"' in advertencia.mensaje
    assert "UCS" in advertencia.sugerencia  # explica qué algoritmos se excluyen


def test_costo_cero_no_es_negativo():
    resultado = cargar_texto('{"A":{"B":0},"B":{}}')
    assert resultado.ok
    assert resultado.incidencias == []


def test_costos_negativos_se_agrupan_en_una_advertencia():
    resultado = cargar_texto('{"A":{"B":-1,"C":-2},"B":{"C":-3},"C":{}}')
    assert resultado.ok
    advertencias = _advertencias(resultado)
    assert len(advertencias) == 1
    assert "3 aristas" in advertencias[0].mensaje


def test_vecino_inexistente_un_solo_error():
    resultado = cargar_texto('{"A":["Z"]}')
    assert resultado.ok is False and resultado.problema is None
    assert len(resultado.incidencias) == 1  # la del cargador, sin duplicarla
    assert resultado.incidencias[0].severidad == "error"


def test_bucle_y_vecino_duplicado_dan_dos_advertencias():
    resultado = cargar_texto('{"A":["A","B","B"],"B":[]}')
    assert resultado.ok
    advertencias = _advertencias(resultado)
    assert len(advertencias) == 2
    assert sum("bucle" in a.mensaje for a in advertencias) == 1
    assert sum("duplicado" in a.mensaje for a in advertencias) == 1
    assert list(resultado.problema.adyacencia["A"]) == ["B"]
    assert resultado.problema.adyacencia["A"]["B"] == 1.0


def test_bucle_con_costos_se_elimina():
    resultado = cargar_texto('{"A":{"A":5,"B":2},"B":{"A":2}}')
    assert resultado.ok
    assert resultado.problema.adyacencia == {"A": {"B": 2.0}, "B": {"A": 2.0}}
    advertencias = _advertencias(resultado)
    assert len(advertencias) == 1
    assert "bucle" in advertencias[0].mensaje


def test_bucle_no_cambia_el_tipo_del_grafo():
    """Un árbol con un bucle sigue siendo árbol una vez eliminado el bucle."""
    problema = cargar_texto('{"A":["A","B"],"B":["A"]}').problema
    assert problema.tipo == "arbol"
    assert problema.dirigido is False


def test_duplicados_se_detectan_tras_normalizar_los_nombres():
    resultado = cargar_texto('{"1":[2,"2"],"2":[]}')
    assert resultado.ok
    mensajes = [a.mensaje for a in _advertencias(resultado)]
    assert sum("duplicado" in m for m in mensajes) == 1


def test_validador_y_cargador_ven_los_mismos_nodos_y_duplicados():
    """El validador cuenta y detecta repetidos sobre el crudo con la misma normalización
    de nombres (entero → texto, texto tal cual) que usa el cargador al construir el grafo."""
    texto = (
        '{"1": [2, "2", "ñandú", 3], "2": ["1", "😀", "1"], "ñandú": [], "x y": [1],'
        ' "3": [], "😀": []}'
    )
    datos = json.loads(texto)
    resultado = cargar_texto(texto)
    assert resultado.ok
    adyacencia = resultado.problema.adyacencia
    assert list(_nombres_de_nodos(datos)) == list(adyacencia)
    repetidos = _vecinos_duplicados(datos)
    assert repetidos == [("1", "2", 2), ("2", "1", 2)]
    for origen, vecinos in datos.items():  # lo que el validador cuenta como repetido es lo que el cargador fundió
        perdidos = sum(veces - 1 for o, _, veces in repetidos if o == origen)
        assert perdidos == len(vecinos) - len(adyacencia[origen])

    # Un booleano, null o decimal no es un nombre de nodo para ninguno de los dos
    # (``True`` no se convierte en "1" ni en "True").
    invalidos = '{"A": ["B", true, null, 1.5, 1], "B": []}'
    assert list(_nombres_de_nodos(json.loads(invalidos))) == ["A", "B", "1"]
    assert cargar_texto(invalidos).ok is False  # el cargador los rechaza como vecinos


def test_muchos_duplicados_y_bucles_se_agrupan():
    texto = json.dumps({f"n{i}": [f"n{i}", f"n{(i + 1) % 30}", f"n{(i + 1) % 30}"] for i in range(30)})
    resultado = cargar_texto(texto)
    assert resultado.ok
    advertencias = _advertencias(resultado)
    assert len(advertencias) == 2
    assert all("30" in a.mensaje for a in advertencias)


def test_no_conexo():
    resultado = cargar_texto('{"A":["B"],"B":["A"],"C":[]}')
    assert resultado.ok
    advertencias = _advertencias(resultado)
    assert len(advertencias) == 1
    assert "conexo" in advertencias[0].mensaje
    assert '"C"' in advertencias[0].mensaje


def test_grafo_dirigido_conexo_sin_advertencias():
    resultado = cargar_texto('{"A":["B"],"B":["C"],"C":[]}')
    assert resultado.ok
    assert resultado.incidencias == []


def test_ejemplos_no_tienen_incidencias_inesperadas():
    for nombre in ("grafo_lista.json", "grafo_costos.json", "arbol_dirigido.json",
                   "laberinto_clase.json", "laberinto_notas.json"):
        assert cargar_ejemplo(nombre).incidencias == [], nombre


# ---------------------------------------------------------------------------
# Límites
# ---------------------------------------------------------------------------

def _cadena(nodos):
    """Grafo en cadena n0 → n1 → ... con ``nodos`` nodos."""
    datos = {f"n{i}": [f"n{i + 1}"] for i in range(nodos - 1)}
    datos[f"n{nodos - 1}"] = []
    return json.dumps(datos)


def _con_aristas(aristas):
    """1000 nodos con 20 vecinos cada uno; las aristas que sobran van al nodo n0."""
    nodos = 1000
    datos = {
        f"n{i}": [f"n{(i + paso) % nodos}" for paso in range(1, 21)]
        for i in range(nodos)
    }
    extra = aristas - 20 * nodos
    datos["n0"] += [f"n{paso}" for paso in range(21, 21 + extra)]
    return json.dumps(datos)


def test_limite_de_nodos():
    en_el_limite = cargar_texto(_cadena(MAX_NODOS))
    assert en_el_limite.ok
    assert en_el_limite.incidencias == []

    mensaje = _un_error(_cadena(MAX_NODOS + 1), "nodos")
    assert "2,001" in mensaje and "2,000" in mensaje


def test_limite_de_nodos_cuenta_los_vecinos_sin_entrada_propia():
    datos = json.loads(_cadena(MAX_NODOS))
    datos["n0"].append("fuera")  # el nodo 2001 solo existe como vecino
    _un_error(json.dumps(datos), "nodos")


def test_limite_de_aristas():
    assert cargar_texto(_con_aristas(MAX_ARISTAS)).ok
    mensaje = _un_error(_con_aristas(MAX_ARISTAS + 1), "aristas")
    assert "20,001" in mensaje and "20,000" in mensaje


def test_limites_en_el_formato_extendido_y_con_costos():
    texto = json.dumps({"grafo": json.loads(_cadena(MAX_NODOS + 1)), "inicio": "n0"})
    _un_error(texto, "nodos")

    costos = {f"n{i}": {f"n{i + 1}": 1} for i in range(MAX_NODOS)}
    costos[f"n{MAX_NODOS}"] = {}
    _un_error(json.dumps(costos), "nodos")


def test_validar_problema_tambien_aplica_los_limites():
    adyacencia = {f"n{i}": {} for i in range(MAX_NODOS + 1)}
    problema = ProblemaGrafo(adyacencia, True, False, "grafo")
    incidencias = validar_problema(problema)
    assert [i.severidad for i in incidencias] == ["error"]


# ---------------------------------------------------------------------------
# Laberinto
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "texto, palabra",
    [
        ('{"laberinto": []}', "vacía"),
        ('{"laberinto": [[0,1],[0]]}', "longitud"),
        ('{"laberinto": [[0,2]]}', "celda"),
        ('{"laberinto": "x"}', "formato"),
        ('{"laberinto": [[0,true]]}', "celda"),
        ('{"laberinto": [[]]}', "vacía"),
        ('{"laberinto": [[0,1],[]]}', "vacía"),
        ('{"laberinto": [[0,1.0]]}', "celda"),
        ('{"laberinto": [[0,-1]]}', "celda"),
        ('{"laberinto": [[0,[1]]]}', "celda"),
        ('{"laberinto": [[{"a":1},0]]}', "celda"),
        ('{"laberinto": [[0,null],[1,"x"]]}', "celdas"),
    ],
)
def test_laberinto_invalido(texto, palabra):
    _un_error(texto, palabra)


def test_laberinto_irregular_nombra_las_filas():
    mensaje = _un_error('{"laberinto": [[0,1],[0,1],[0]]}', "longitud")
    assert "fila 2" in mensaje


def test_laberinto_celdas_invalidas_se_agrupan_en_un_error():
    mensaje = _un_error('{"laberinto": [[0,2,3],[4,0,"x"]]}', "celdas")
    assert "4" in mensaje  # cuenta total de celdas inválidas
    assert "fila 0, columna 1" in mensaje


def test_laberinto_valido_sigue_cargando():
    resultado = cargar_texto('{"laberinto": [[0,1],[0,0]], "inicio": [0,0]}')
    assert resultado.ok
    assert resultado.incidencias == []
    assert resultado.problema.matriz == [[0, 1], [0, 0]]


def test_laberinto_con_nombre_de_nodo_no_se_valida_como_matriz():
    """Un nodo llamado "laberinto" es un grafo y no se le exige ser 0/1."""
    resultado = cargar_texto('{"laberinto":["A"],"A":["laberinto"]}')
    assert resultado.ok


# ---------------------------------------------------------------------------
# Nombres de nodo que no se pueden guardar como texto
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "texto",
    [
        '{"\\ud800": ["B"], "B": []}',
        '{"A": ["\\ud800"]}',
        '{"A": {"\\udfff": 1}}',
        '{"grafo": {"A": ["x\\ud800"]}}',
    ],
    ids=["clave", "vecino", "costos", "extendido"],
)
def test_nombre_de_nodo_no_codificable_es_error(texto):
    mensaje = _un_error(texto, "nodo")
    assert "\\ud800" in mensaje or "\\udfff" in mensaje
    mensaje.encode("utf-8")  # el propio mensaje sí se puede mostrar


def test_los_mensajes_siempre_se_pueden_codificar():
    resultado = cargar_texto('{"A": {"B": "\\ud800"}}')  # costo inválido con sustituto suelto
    assert resultado.ok is False
    for incidencia in resultado.incidencias:
        for campo in (incidencia.ubicacion, incidencia.mensaje, incidencia.sugerencia):
            campo.encode("utf-8")


# ---------------------------------------------------------------------------
# validar_crudo y validar_problema usados directamente
# ---------------------------------------------------------------------------

def test_validar_crudo_directo():
    assert validar_crudo({"A": ["B"], "B": []}) == []
    assert validar_crudo([1, 2]) == []  # una raíz que no es objeto la informa el cargador
    assert validar_crudo({"funcion_objetivo": "x", "variables": 3}) == []
    errores = validar_crudo({"laberinto": [[0, 9]]})
    assert [i.severidad for i in errores] == ["error"]
    assert errores[0].ubicacion.startswith("laberinto")
    for celda in (True, 1.0, "1", None, [1]):  # solo el entero 0 o 1 es una celda válida
        assert len(validar_crudo({"laberinto": [[0, celda]]})) == 1, celda

    # El límite de nodos cuenta los vecinos que no tienen entrada propia, y se
    # comprueba antes de normalizar (sin construir el grafo).
    datos = json.loads(_cadena(MAX_NODOS))
    datos["n0"].append("fuera")
    assert [i.severidad for i in validar_crudo(datos)] == ["error"]


def test_validar_problema_directo_quita_bucles():
    problema = ProblemaGrafo({"A": {"A": 1.0, "B": 2.0}, "B": {}}, True, True, "grafo")
    incidencias = validar_problema(problema)
    assert [i.severidad for i in incidencias] == ["advertencia"]
    assert problema.adyacencia == {"A": {"B": 2.0}, "B": {}}
    assert validar_problema(problema) == []  # ya no quedan bucles


def test_validar_problema_ignora_laberintos():
    assert validar_problema(ProblemaLaberinto([[0, 0]])) == []


def test_un_error_de_validar_problema_descarta_el_problema(monkeypatch):
    from integradora.datos import cargador

    error = Incidencia("error", "raíz", "Grafo inválido.")
    monkeypatch.setattr(cargador, "validar_problema", lambda p: [error])
    resultado = cargar_texto('{"A":["B"],"B":[]}')
    assert resultado.ok is False
    assert resultado.problema is None
    assert error in resultado.incidencias


def test_los_validadores_nunca_lanzan():
    roto = ProblemaGrafo(None, True, False, "grafo")  # adyacencia imposible
    incidencias = validar_problema(roto)
    assert len(incidencias) == 1
    assert incidencias[0].severidad == "error"
    assert "inesperado" in incidencias[0].mensaje

    assert validar_seleccion(roto, "A", "B")[0].severidad == "error"


# ---------------------------------------------------------------------------
# validar_seleccion
# ---------------------------------------------------------------------------

def test_validar_seleccion():
    grafo = cargar_texto('{"A":["B"],"B":["A"]}').problema
    assert validar_seleccion(grafo, "A", "B") == []

    inexistente = validar_seleccion(grafo, "A", "Z")
    assert [i.severidad for i in inexistente] == ["error"]
    assert '"Z"' in inexistente[0].mensaje
    assert inexistente[0].ubicacion == "objetivo"

    ambos = validar_seleccion(grafo, "X", "Z")
    assert [i.ubicacion for i in ambos] == ["inicio", "objetivo"]

    laberinto = cargar_ejemplo("laberinto_notas.json").problema
    pared = validar_seleccion(laberinto, (0, 2), (3, 3))
    assert [i.severidad for i in pared] == ["error"]
    assert "pared" in pared[0].mensaje
    assert pared[0].ubicacion == "inicio"

    fuera = validar_seleccion(laberinto, (0, 0), (9, 9))
    assert [i.severidad for i in fuera] == ["error"]
    assert "fuera" in fuera[0].mensaje
    assert fuera[0].ubicacion == "objetivo"

    assert validar_seleccion(laberinto, (0, 0), (3, 3)) == []


def test_validar_seleccion_inicio_igual_a_objetivo():
    grafo = cargar_texto('{"A":["B"],"B":[]}').problema
    assert validar_seleccion(grafo, "A", "A") == []
    laberinto = cargar_ejemplo("laberinto_notas.json").problema
    assert validar_seleccion(laberinto, (0, 0), (0, 0)) == []


@pytest.mark.parametrize("celda", [(-1, 0), (0, -1), (4, 0), (0, 4), (10**9, 0)])
def test_validar_seleccion_rango_del_laberinto(celda):
    laberinto = cargar_ejemplo("laberinto_notas.json").problema
    errores = validar_seleccion(laberinto, celda, (0, 0))
    assert len(errores) == 1
    assert "fuera" in errores[0].mensaje


@pytest.mark.parametrize(
    "valor", [None, "A", 1, 1.5, True, [0], [0, 1, 2], ["a", "b"], [0, True], {"f": 0}]
)
def test_validar_seleccion_valores_raros_en_el_laberinto(valor):
    laberinto = cargar_ejemplo("laberinto_notas.json").problema
    errores = validar_seleccion(laberinto, valor, (0, 0))
    assert [i.severidad for i in errores] == ["error"]
    assert errores[0].ubicacion == "inicio"


def test_validar_seleccion_acepta_listas_como_celdas():
    laberinto = cargar_ejemplo("laberinto_notas.json").problema
    assert validar_seleccion(laberinto, [0, 0], [3, 3]) == []


@pytest.mark.parametrize("valor", [None, 1, ["A"], {"A": 1}, ("A",), 1.5, True])
def test_validar_seleccion_valores_raros_en_el_grafo(valor):
    grafo = cargar_texto('{"A":["B"],"B":[]}').problema
    errores = validar_seleccion(grafo, "A", valor)
    assert [i.severidad for i in errores] == ["error"]
    assert errores[0].ubicacion == "objetivo"
    if valor is None:
        assert "falta elegir" in errores[0].mensaje.lower()


def test_validar_seleccion_optimizacion_no_tiene_seleccion():
    optimizacion = cargar_ejemplo("optimizacion_funcion.json").problema
    assert validar_seleccion(optimizacion, None, None) == []


# ---------------------------------------------------------------------------
# Optimización: expresiones, variables y parámetros del genético
# ---------------------------------------------------------------------------

def _optimizacion_json(**cambios):
    """JSON de una optimización válida (2 variables, 1 restricción) con ``cambios``."""
    datos = {
        "funcion_objetivo": "-(x - 3)**2 - (y + 1)**2 + 10",
        "objetivo": "max",
        "variables": {"x": [-10, 10], "y": [-10, 10]},
        "restricciones": ["x + y <= 4"],
        "parametros": {"poblacion": 60, "generaciones": 120, "elitismo": 2},
    }
    datos.update(cambios)
    return json.dumps(datos)


def _parametros(**valores):
    return {"parametros": valores}


def _solo_un_error(texto, ubicacion, palabra):
    """Carga ``texto``, exige un único error en ``ubicacion`` y devuelve la incidencia."""
    resultado = cargar_texto(texto)
    assert resultado.ok is False
    assert resultado.problema is None
    errores = _errores(resultado)
    assert [e.ubicacion for e in errores] == [ubicacion], errores
    assert palabra in errores[0].mensaje.lower(), errores[0].mensaje
    assert errores[0].sugerencia
    assert _sin_error_inesperado(resultado.incidencias)
    for campo in (errores[0].ubicacion, errores[0].mensaje, errores[0].sugerencia):
        campo.encode("utf-8")
        assert "Traceback" not in campo
    return errores[0]


def test_ejemplo_de_optimizacion_no_tiene_incidencias():
    resultado = cargar_ejemplo("optimizacion_funcion.json")
    assert resultado.ok
    assert resultado.incidencias == []
    assert _optimizacion_json() and cargar_texto(_optimizacion_json()).incidencias == []


@pytest.mark.parametrize(
    "cambios, ubicacion, palabra",
    [
        # Función objetivo
        ({"funcion_objetivo": "x +"}, "funcion_objetivo", "función objetivo"),
        ({"funcion_objetivo": "x + z"}, "funcion_objetivo", '"z"'),
        ({"funcion_objetivo": "x.real"}, "funcion_objetivo", "atributos"),
        ({"funcion_objetivo": "x^2"}, "funcion_objetivo", "**"),
        ({"funcion_objetivo": "x <= 1"}, "funcion_objetivo", "comparaci"),
        ({"funcion_objetivo": "__import__('os')"}, "funcion_objetivo", "__import__"),
        ({"funcion_objetivo": "x" * 501}, "funcion_objetivo", "501"),
        ({"funcion_objetivo": "\ud800"}, "funcion_objetivo", "función objetivo"),
        # Restricciones (la ubicación cuenta desde 0)
        ({"restricciones": ["x + y"]}, "restricciones[0]", "comparaci"),
        ({"restricciones": ["x <= 1", "1 < x < 3"]}, "restricciones[1]", "encadenar"),
        ({"restricciones": ["x <= 1", "x <= 2", "x != y"]}, "restricciones[2]", "!="),
        ({"restricciones": ["x + w <= 4"]}, "restricciones[0]", '"w"'),
        ({"restricciones": ["x <= \ud800"]}, "restricciones[0]", "restricción"),
        # Variables
        ({"variables": {"x": [5, 1], "y": [0, 1]}}, "variables.x", "mínimo"),
        ({"variables": {"x": {"min": 0.2, "max": 0.8, "tipo": "entero"}, "y": [0, 1]}},
         "variables.x", "entero"),
        # Parámetros
        (_parametros(poblacion=1), "parametros.poblacion", "población"),
        (_parametros(poblacion=0), "parametros.poblacion", "población"),
        (_parametros(generaciones=0), "parametros.generaciones", "generaciones"),
        (_parametros(generaciones=-5), "parametros.generaciones", "generaciones"),
        (_parametros(prob_mutacion=1.5), "parametros.prob_mutacion", "mutación"),
        (_parametros(prob_mutacion=-0.1), "parametros.prob_mutacion", "mutación"),
        (_parametros(prob_cruce=2), "parametros.prob_cruce", "cruce"),
        (_parametros(poblacion=10, elitismo=10), "parametros.elitismo", "elitismo"),
        (_parametros(poblacion=10, elitismo=11), "parametros.elitismo", "elitismo"),
        (_parametros(elitismo=-1), "parametros.elitismo", "elitismo"),
        (_parametros(poblacion=1001, generaciones=1000), "parametros", "evaluaciones"),
        (_parametros(poblacion=10**18, generaciones=10**18), "parametros", "evaluaciones"),
    ],
)
def test_optimizacion_invalida_es_un_error_ubicado(cambios, ubicacion, palabra):
    _solo_un_error(_optimizacion_json(**cambios), ubicacion, palabra)


@pytest.mark.parametrize(
    "nombre", ["sin", "cos", "pi", "e", "min", "class", "if", "None", "2x", "x y", "x-y", "", "\ud800", "ﬁ"]
)
def test_nombre_de_variable_invalido_es_error_en_esa_variable(nombre):
    texto = _optimizacion_json(
        funcion_objetivo="1", restricciones=[], variables={nombre: [0, 1]}
    )
    error = _solo_un_error(texto, f"variables.{nombre}".encode("utf-8", "backslashreplace").decode(), "nombre")
    assert "variable" in error.mensaje.lower()


def test_los_limites_exactos_son_validos():
    fronteras = [
        _optimizacion_json(**_parametros(poblacion=1000, generaciones=1000)),
        _optimizacion_json(**_parametros(poblacion=2, generaciones=1, elitismo=0)),
        _optimizacion_json(**_parametros(poblacion=2, elitismo=1)),
        _optimizacion_json(**_parametros(prob_cruce=0, prob_mutacion=1)),
        _optimizacion_json(variables={"x": [3, 3], "y": [0, 1]}),  # min == max
        _optimizacion_json(variables={"x": {"min": 0.5, "max": 1.5, "tipo": "entero"}, "y": [0, 1]}),
        _optimizacion_json(variables={"x": {"min": -3, "max": -3, "tipo": "entero"}, "y": [0, 1]}),
        _optimizacion_json(restricciones=["x == 1", "x >= y", "x < 3", "y > -3"]),
        _optimizacion_json(restricciones=[]),
    ]
    for texto in fronteras:
        resultado = cargar_texto(texto)
        assert resultado.ok and resultado.incidencias == [], (texto, resultado.incidencias)


def test_se_reportan_todos_los_errores_de_una_vez():
    texto = _optimizacion_json(
        funcion_objetivo="x +",
        restricciones=["y", "x <= 1"],
        variables={"x": [2, 1], "y": [0, 1]},
        **_parametros(poblacion=1, prob_cruce=3),
    )
    resultado = cargar_texto(texto)
    ubicaciones = {i.ubicacion for i in _errores(resultado)}
    assert ubicaciones == {
        "funcion_objetivo", "restricciones[0]", "variables.x",
        "parametros.poblacion", "parametros.prob_cruce",
    }


def test_el_elitismo_no_se_compara_con_una_poblacion_invalida():
    # Con poblacion = 1 el elitismo por defecto (2) no añade un segundo error.
    _solo_un_error(_optimizacion_json(**_parametros(poblacion=1)), "parametros.poblacion", "población")


def test_mas_de_diez_variables_es_advertencia():
    def con(n):
        nombres = [f"v{i}" for i in range(n)]
        return cargar_texto(_optimizacion_json(
            funcion_objetivo=" + ".join(nombres), restricciones=[],
            variables={nombre: [0, 1] for nombre in nombres},
        ))

    assert con(MAX_VARIABLES).incidencias == []
    resultado = con(MAX_VARIABLES + 1)
    assert resultado.ok  # solo avisa
    assert [(i.severidad, i.ubicacion) for i in resultado.incidencias] == [("advertencia", "variables")]
    assert "11" in resultado.incidencias[0].mensaje


def test_limite_de_restricciones():
    validas = [f"x <= {i}" for i in range(MAX_RESTRICCIONES)]
    assert cargar_texto(_optimizacion_json(restricciones=validas)).incidencias == []
    # Con 101 no se compila ninguna: un solo error, aunque todas estén mal escritas.
    rotas = ["x +"] * (MAX_RESTRICCIONES + 1)
    error = _solo_un_error(_optimizacion_json(restricciones=rotas), "restricciones", "101")
    assert str(MAX_RESTRICCIONES) in error.mensaje


def test_limite_de_evaluaciones():
    assert cargar_texto(_optimizacion_json(**_parametros(poblacion=1000, generaciones=1000))).ok
    error = _solo_un_error(
        _optimizacion_json(**_parametros(poblacion=1000, generaciones=1001)), "parametros", "evaluaciones"
    )
    assert "1,001,000" in error.mensaje and "1,000,000" in error.mensaje


def test_muchas_variables_con_el_mismo_problema_se_agrupan():
    variables = {f"v{i}": [5, 1] for i in range(500)}
    error = _solo_un_error(
        _optimizacion_json(funcion_objetivo="v0", restricciones=[], variables=variables),
        "variables.v0", "500",
    )
    assert len(error.mensaje) < 400
    nombres = {"sin": [0, 1], "cos": [0, 1], "pi": [0, 1], "x": [0, 1]}
    error = _solo_un_error(
        _optimizacion_json(funcion_objetivo="x", restricciones=[], variables=nombres),
        "variables.sin", "función o constante",
    )
    assert "Otras 2 variables" in error.mensaje


def test_los_mensajes_largos_se_acortan():
    nombre = "v" * 5000
    resultado = cargar_texto(_optimizacion_json(
        funcion_objetivo="w" * 400, restricciones=["z" * 400 + " <= 1"],
        variables={nombre: [2, 1]},
    ))
    for incidencia in resultado.incidencias:
        assert len(incidencia.mensaje) < 400 and len(incidencia.ubicacion) < 100


def test_validar_problema_directo_de_optimizacion():
    problema = cargar_ejemplo("optimizacion_funcion.json").problema
    assert isinstance(problema, ProblemaOptimizacion)
    assert validar_problema(problema) == []
    problema.funcion = "x +"
    assert [i.ubicacion for i in validar_problema(problema)] == ["funcion_objetivo"]


@pytest.mark.parametrize(
    "problema",
    [
        ProblemaOptimizacion("max", None, {"x": Variable(0, 1)}, [], ParametrosGA()),
        ProblemaOptimizacion("max", "x", {"x": Variable(0, 1)}, [None, 5], ParametrosGA()),
        ProblemaOptimizacion("max", "x", {1: Variable(0, 1)}, [], ParametrosGA()),
        ProblemaOptimizacion("max", "x", {"x": Variable("a", None)}, [], ParametrosGA()),
        ProblemaOptimizacion("max", "x", {"x": Variable(0, 1, "entero")}, [], ParametrosGA(poblacion=None)),
        ProblemaOptimizacion("max", "x", {"x": Variable(float("nan"), float("inf"), "entero")}, [], ParametrosGA()),
        ProblemaOptimizacion("max", "x", {"x": Variable(0, 1)}, [], ParametrosGA(prob_cruce=float("nan"))),
        ProblemaOptimizacion("max", "x", {}, "x <= 1", ParametrosGA()),
        ProblemaOptimizacion("max", "x", {"x": Variable(0, 1)}, [], None),
    ],
)
def test_validar_problema_de_optimizacion_nunca_lanza(problema):
    incidencias = validar_problema(problema)
    assert incidencias and all(isinstance(i, Incidencia) for i in incidencias)


def test_un_nan_en_las_probabilidades_es_error_de_la_probabilidad():
    problema = ProblemaOptimizacion(
        "max", "x", {"x": Variable(0, 1)}, [], ParametrosGA(prob_cruce=float("nan"))
    )
    assert [i.ubicacion for i in validar_problema(problema)] == ["parametros.prob_cruce"]


# ---------------------------------------------------------------------------
# Fuzzing: estructuras aleatorias y "hostiles" no deben lanzar nunca
# ---------------------------------------------------------------------------

_NOMBRES = ["A", "B", "C", "D", "1", "2", "", "ñ", "x y", "laberinto", "grafo"]
_CLAVES_RARAS = [
    "funcion_objetivo", "objetivo", "inicio", "tipo", "dirigido", "variables",
    "heuristica", "posiciones", "parametros", "restricciones", "\ud800",
]
_ESCALARES = [
    None, True, False, 0, 1, -1, 2, 7, 10**20, 0.0, 1.5, -2.5, 1e308,
    "", "A", "B", "x", "2", "max", "min", "x + y", "ñ", "\ud800", "😀",
]


def _escalar(rng):
    return rng.choice(_ESCALARES)


def _aleatorio(rng, profundidad):
    """Estructura JSON cualquiera (dicts, listas, números, textos, null, booleanos)."""
    if profundidad == 0 or rng.random() < 0.3:
        return _escalar(rng)
    if rng.random() < 0.5:
        claves = _NOMBRES + _CLAVES_RARAS
        return {
            rng.choice(claves): _aleatorio(rng, profundidad - 1)
            for _ in range(rng.randint(0, 5))
        }
    return [_aleatorio(rng, profundidad - 1) for _ in range(rng.randint(0, 5))]


def _vecino(rng, nodos):
    """Casi siempre un nodo del grafo (para que haya bucles y repetidos); a veces basura."""
    azar = rng.random()
    if azar < 0.8:
        return rng.choice(nodos)
    if azar < 0.9:
        return rng.choice([1, 2, "Z", "ñ"])
    return _escalar(rng)


def _costo(rng):
    if rng.random() < 0.85:
        return rng.choice([1, 2, 3.5, 0, -1, -2.5])
    return _escalar(rng)


def _grafo_lista(rng):
    nodos = rng.sample(_NOMBRES, rng.randint(1, 6))
    datos = {n: [_vecino(rng, nodos) for _ in range(rng.randint(0, 4))] for n in nodos}
    if rng.random() < 0.2:  # un valor de otro formato: valores mezclados
        datos[rng.choice(nodos)] = {rng.choice(nodos): _costo(rng)}
    return datos


def _grafo_costos(rng):
    nodos = rng.sample(_NOMBRES, rng.randint(1, 6))
    datos = {
        n: {rng.choice(nodos): _costo(rng) for _ in range(rng.randint(0, 4))}
        for n in nodos
    }
    if rng.random() < 0.2:
        datos[rng.choice(nodos)] = [_vecino(rng, nodos)]
    return datos


def _laberinto(rng):
    columnas = rng.randint(1, 4) if rng.random() < 0.95 else 0

    def celda():
        if rng.random() < 0.93:
            return rng.choice([0, 0, 1])
        return _escalar(rng) if rng.random() < 0.6 else _aleatorio(rng, 2)

    matriz = [
        [celda() for _ in range(columnas if rng.random() < 0.93 else rng.randint(0, 4))]
        for _ in range(rng.randint(1, 4) if rng.random() < 0.95 else 0)
    ]
    datos = {"laberinto": matriz}
    for campo in ("inicio", "objetivo"):
        if rng.random() < 0.5:
            datos[campo] = rng.choice([[0, 0], [1, 1], [9, 9], [-1, 0], [0], "x", None, True])
    return datos


def _extendido(rng):
    datos = {"grafo": rng.choice([_grafo_lista, _grafo_costos, _aleatorio_dict])(rng)}
    for campo in ("dirigido", "heuristica", "posiciones", "inicio", "objetivo", "tipo"):
        if rng.random() < 0.4:
            datos[campo] = _aleatorio(rng, 2)
    return datos


def _aleatorio_dict(rng):
    return {rng.choice(_NOMBRES): _aleatorio(rng, 2) for _ in range(rng.randint(0, 3))}


def _optimizacion(rng):
    # Casi siempre bien formada (la función y la restricción usan x e y, que existen)
    # y con una parte corrupta al azar: así hay problemas que cargan y otros que no.
    datos = {"funcion_objetivo": rng.choice(["x + y"] * 4 + ["x", "", "\ud800"])}
    if rng.random() < 0.95:
        datos["objetivo"] = rng.choice(["max", "min"] * 5 + ["maximo", None, 3])
    if rng.random() < 0.95:
        nombres = ["x", "y"] if rng.random() < 0.7 else [
            rng.choice(["x", "y", "z"]) for _ in range(rng.randint(1, 3))
        ]
        datos["variables"] = {
            nombre: rng.choice(
                [[0, 1], [-5, 5], {"min": 0, "max": 3, "tipo": "entero"}] * 10
                + [[1], "x", None, {"min": "a"}]
            )
            for nombre in nombres
        }
    if rng.random() < 0.4:
        datos["restricciones"] = rng.choice([[], ["x < 3"], ["x < 3"], ["x < 3"], "x < 3", [1], None])
    if rng.random() < 0.4:
        datos["parametros"] = rng.choice(
            [{}, {"poblacion": 10}, {"poblacion": 10}, {"poblacion": "a"}, {"otro": 1}, 3]
        )
    return datos


_CONSTRUCTORES = [
    lambda rng: _aleatorio(rng, 4),
    _grafo_lista,
    _grafo_costos,
    _laberinto,
    _extendido,
    _optimizacion,
]


def _seleccion_al_azar(rng, problema):
    nodos = list(problema.adyacencia) if isinstance(problema, ProblemaGrafo) else []
    opciones = [
        None, True, 0, 1, -1, 1.5, "", "Z", [], [0], [0, 0], [9, 9], [-1, 0],
        (0, 0), (1, 1), (0, 1, 2), {}, {"a": 1}, ["A", "B"], "\ud800",
        [0, True], [1.0, 0], 10**20,
    ] + nodos
    return rng.choice(opciones), rng.choice(opciones)


def test_fuzz_cargar_texto_nunca_lanza():
    rng = random.Random(0)
    resumen = {"grafo": 0, "laberinto": 0, "optimizacion": 0, "rechazados": 0}
    palabras = set()
    for caso in range(500):
        datos = _CONSTRUCTORES[caso % len(_CONSTRUCTORES)](rng)
        texto = json.dumps(datos)

        resultado = cargar_texto(texto)  # no debe lanzar
        assert _sin_error_inesperado(resultado.incidencias), texto
        hay_error = bool(_errores(resultado))
        if resultado.ok:
            assert resultado.problema is not None, texto
        if hay_error:
            assert resultado.problema is None, texto  # un error nunca deja un problema a medias
        for incidencia in resultado.incidencias:
            assert incidencia.severidad in ("error", "advertencia")
            for campo in (incidencia.ubicacion, incidencia.mensaje, incidencia.sugerencia):
                campo.encode("utf-8")  # todo mensaje se puede mostrar en pantalla
            palabras.update(
                p for p in ("bucle", "duplicado", "conexo", "negativo", "formato", "mezcla")
                if p in incidencia.mensaje
            )

        # Los validadores, llamados solos sobre los mismos datos, tampoco lanzan.
        crudo = validar_crudo(json.loads(texto))
        assert _sin_error_inesperado(crudo), texto

        problema = resultado.problema
        if problema is None:
            resumen["rechazados"] += 1
            continue
        if isinstance(problema, ProblemaGrafo):
            resumen["grafo"] += 1
            # Tras validar no quedan bucles ni dependencias de nodos inexistentes.
            assert all(n not in destinos for n, destinos in problema.adyacencia.items())
            assert all(d in problema.adyacencia for ds in problema.adyacencia.values() for d in ds)
            repetida = validar_problema(problema)
            assert all(
                i.severidad == "advertencia" and "bucle" not in i.mensaje for i in repetida
            )
        elif isinstance(problema, ProblemaLaberinto):
            resumen["laberinto"] += 1
            assert len({len(fila) for fila in problema.matriz}) == 1
            assert all(celda in (0, 1) for fila in problema.matriz for celda in fila)
        else:
            resumen["optimizacion"] += 1
        for _ in range(3):
            inicio, objetivo = _seleccion_al_azar(rng, problema)
            incidencias = validar_seleccion(problema, inicio, objetivo)
            assert _sin_error_inesperado(incidencias)
            assert all(isinstance(i, Incidencia) for i in incidencias)

    # El fuzz no es vacuo: hay casos que cargan de cada tipo, casos rechazados y
    # las reglas del validador llegan a dispararse.
    assert resumen["grafo"] >= 40, resumen
    assert resumen["laberinto"] >= 30, resumen
    assert resumen["optimizacion"] >= 10, resumen
    assert resumen["rechazados"] >= 100, resumen
    assert palabras >= {"bucle", "duplicado", "conexo", "negativo", "formato"}, palabras


def test_validar_problema_paisaje():
    from integradora.datos.modelos import ParametrosGA, ProblemaPaisaje

    bueno = ProblemaPaisaje(0.0, 2.0, 1.0, [1.0, 2.0, 3.0])
    assert validar_problema(bueno) == []
    malo = ProblemaPaisaje(0.0, 2.0, 1.0, [1.0, 2.0, 3.0], parametros=ParametrosGA(poblacion=1))
    assert [i.severidad for i in validar_problema(malo)] == ["error"]
    # no coincide el número de valores con el dominio
    incoherente = ProblemaPaisaje(0.0, 5.0, 1.0, [1.0, 2.0, 3.0])
    assert [i.severidad for i in validar_problema(incoherente)] == ["error"]


def test_validar_crudo_de_paisaje_no_se_confunde_con_un_grafo():
    datos = {"tipo": "optimizacion", "problema": "paisaje_discreto",
             "dominio": {"min": 0, "max": 1, "paso": 1}, "valores_objetivo": [1, 2]}
    assert detectar_formato(datos) == "paisaje"
    assert validar_crudo(datos) == []
