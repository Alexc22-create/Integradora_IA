"""Pruebas del cargador de JSON: formatos, normalización y entradas hostiles."""
import pytest

from integradora.datos import cargador
from integradora.datos.cargador import (
    cargar_archivo,
    cargar_ejemplo,
    cargar_texto,
    detectar_formato,
    listar_ejemplos,
)
from integradora.datos.modelos import (
    Heuristica,
    ProblemaPaisaje,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    Variable,
)


def _errores(resultado):
    return [i for i in resultado.incidencias if i.severidad == "error"]


def _advertencias(resultado):
    return [i for i in resultado.incidencias if i.severidad == "advertencia"]


def _sin_error_inesperado(resultado):
    """La red de seguridad del cargador no debe haberse activado."""
    return not any("error inesperado" in i.mensaje for i in resultado.incidencias)


def test_grafo_lista():
    resultado = cargar_ejemplo("grafo_lista.json")
    problema = resultado.problema
    assert resultado.ok
    assert isinstance(problema, ProblemaGrafo)
    assert problema.tipo == "grafo"
    assert problema.dirigido is False
    assert problema.ponderado is False
    assert list(problema.adyacencia["E"]) == ["B", "C", "G", "H"]
    assert problema.adyacencia["E"]["B"] == 1.0


def test_grafo_costos():
    problema = cargar_ejemplo("grafo_costos.json").problema
    assert isinstance(problema, ProblemaGrafo)
    assert problema.ponderado is True
    assert problema.adyacencia["C"]["F"] == 2.0


def test_dirigido():
    sin_inversa = cargar_texto('{"A":["B"],"B":[]}').problema
    assert sin_inversa.dirigido is True

    costo_distinto = cargar_texto('{"A":{"B":2},"B":{"A":3}}').problema
    assert costo_distinto.dirigido is True

    simetrico = cargar_texto('{"A":{"B":2},"B":{"A":2}}').problema
    assert simetrico.dirigido is False

    forzado = cargar_texto(
        '{"dirigido": true, "grafo": {"A":{"B":2},"B":{"A":2}}}'
    ).problema
    assert forzado.dirigido is True


def test_arbol():
    dirigido = cargar_ejemplo("arbol_dirigido.json").problema
    assert dirigido.tipo == "arbol"
    assert dirigido.dirigido is True

    no_dirigido = cargar_texto('{"A":["B"],"B":["A","C"],"C":["B"]}').problema
    assert no_dirigido.tipo == "arbol"
    assert no_dirigido.dirigido is False

    assert cargar_ejemplo("grafo_lista.json").problema.tipo == "grafo"


def test_laberinto():
    notas = cargar_ejemplo("laberinto_notas.json").problema
    assert isinstance(notas, ProblemaLaberinto)
    assert len(notas.matriz) == 4
    assert all(len(fila) == 4 for fila in notas.matriz)
    assert notas.inicio is None

    clase = cargar_ejemplo("laberinto_clase.json").problema
    assert len(clase.matriz) == 10
    assert all(len(fila) == 12 for fila in clase.matriz)
    assert clase.inicio == (0, 0)
    assert clase.objetivo == (9, 11)


def test_optimizacion():
    resultado = cargar_ejemplo("optimizacion_funcion.json")
    problema = resultado.problema
    assert resultado.ok
    assert isinstance(problema, ProblemaOptimizacion)
    assert problema.objetivo == "max"
    assert problema.variables["x"] == Variable(-10.0, 10.0, "real")
    assert problema.variables["y"] == Variable(-10.0, 10.0, "real")
    assert problema.restricciones == ["x + y <= 4"]
    assert problema.parametros.semilla == 42


def test_extendido():
    resultado = cargar_ejemplo("grafo_extendido.json")
    problema = resultado.problema
    assert resultado.ok
    assert isinstance(problema, ProblemaGrafo)
    assert problema.heuristica == Heuristica(
        "H",
        {"A": 8.0, "B": 10.0, "C": 4.0, "D": 9.0,
         "E": 4.0, "F": 2.0, "G": 6.0, "H": 0.0},
    )
    assert problema.heuristica.valores["A"] == 8.0
    assert problema.inicio == "A"
    assert problema.objetivo == "H"
    assert problema.posiciones["A"] == (0.0, 2.0)
    assert problema.ponderado is True
    assert problema.dirigido is False


def test_nombres_de_nodo_intactos():
    texto = '{"x12":["Ñandú"],"Ñandú":["con espacio","1"],"con espacio":[],"1":[]}'
    resultado = cargar_texto(texto)
    assert resultado.ok
    assert list(resultado.problema.adyacencia) == [
        "x12", "Ñandú", "con espacio", "1",
    ]
    assert list(resultado.problema.adyacencia["Ñandú"]) == ["con espacio", "1"]


def test_nodos_numericos_se_normalizan():
    resultado = cargar_texto('{"1":[2,3],"2":[],"3":[]}')
    assert resultado.ok
    assert len(resultado.incidencias) == 1
    assert resultado.incidencias[0].severidad == "advertencia"
    assert list(resultado.problema.adyacencia["1"]) == ["2", "3"]


def test_vecino_inexistente_es_error():
    # Manual §5: se rechazan las referencias a nodos inexistentes.
    resultado = cargar_texto('{"A":["B","Z"],"B":["A"]}')
    assert resultado.ok is False and resultado.problema is None
    errores = _errores(resultado)
    assert len(errores) == 1
    assert '"Z"' in errores[0].mensaje
    assert '"Z": []' in errores[0].sugerencia  # dice qué línea agregar
    assert _sin_error_inesperado(resultado)


def test_nodo_llamado_laberinto_o_grafo():
    assert detectar_formato({"laberinto": ["A"], "A": []}) == "grafo_lista"
    resultado = cargar_texto('{"laberinto":["A"],"A":[]}')
    assert isinstance(resultado.problema, ProblemaGrafo)
    assert list(resultado.problema.adyacencia) == ["laberinto", "A"]

    assert detectar_formato({"grafo": ["A"], "A": []}) == "grafo_lista"
    assert detectar_formato({"grafo": {"A": 1}, "A": {"grafo": 1}}) == "grafo_costos"
    assert detectar_formato({"grafo": {"A": {"B": 1}}, "tipo": "grafo"}) == "extendido"
    assert detectar_formato({"laberinto": [[0, 1]]}) == "laberinto"
    assert detectar_formato({"funcion_objetivo": "x"}) == "optimizacion"
    assert detectar_formato({"A": ["B"], "B": {"A": 1}}) is None
    assert detectar_formato([]) is None


def test_json_mal_formado():
    resultado = cargar_texto('{"A": [')
    assert not resultado.ok
    mensajes = [i.mensaje for i in _errores(resultado)]
    assert any("línea 1" in m and "columna" in m for m in mensajes)


def test_cargar_archivo():
    contenido = b'{"A": ["B"], "B": []}'
    assert cargar_archivo("g.json", contenido).ok
    assert cargar_archivo("g.jason", contenido).ok
    assert cargar_archivo("g.txt", contenido).ok
    assert cargar_archivo("G.JSON", contenido).ok

    csv = cargar_archivo("g.csv", contenido)
    assert not csv.ok
    assert "extensión" in csv.incidencias[0].mensaje.lower()

    assert cargar_archivo("g.json", b"\xef\xbb\xbf" + contenido).ok
    assert cargar_texto("\ufeff" + contenido.decode("utf-8")).ok

    no_utf8 = cargar_archivo("g.json", b'{"A": ["\xff"]}')
    assert not no_utf8.ok
    assert "utf-8" in no_utf8.incidencias[0].mensaje.lower()

    grande = cargar_archivo("g.json", b" " * (5 * 1024 * 1024 + 1))
    assert not grande.ok
    assert "tamaño" in grande.incidencias[0].mensaje.lower()


@pytest.mark.parametrize(
    "texto",
    [
        "",
        "   ",
        "null",
        "[]",
        "[1, 2]",
        '"texto"',
        "42",
        '{"A": NaN}',
        '{"A": {"B": Infinity}}',
        '{"A": {"B": 1e999}}',
        "[" * 100000,
        '{"A": [], "A": []}',
    ],
    ids=[
        "vacio", "espacios", "null", "lista_vacia", "lista", "texto", "numero",
        "nan", "infinity", "overflow", "anidado_profundo", "clave_duplicada",
    ],
)
def test_json_hostil(texto):
    resultado = cargar_texto(texto)
    assert resultado.ok is False
    assert resultado.problema is None
    assert len(_errores(resultado)) >= 1
    assert _sin_error_inesperado(resultado)


@pytest.mark.parametrize(
    "texto, palabra",
    [
        # Costos que no son números: texto, booleano, null y enteros gigantes.
        ('{"A": {"B": "2"}}', "costo"),
        ('{"A": {"B": true}}', "costo"),
        ('{"A": {"B": false}}', "costo"),
        ('{"A": {"B": null}}', "costo"),
        ('{"A": {"B": ' + "9" * 400 + "}}", "costo"),
        ('{"A": {"B": ' + "9" * 5000 + "}}", "dígitos"),
        # Vecinos que no son nombres de nodo.
        ('{"A": [null]}', "vecino"),
        ('{"A": [1.5]}', "vecino"),
        ('{"A": [true]}', "vecino"),
        # Formatos no reconocidos.
        ("{}", "vacío"),
        ('{"A": 1}', "formato"),
        ('{"A": ["B"], "B": {"A": 1}}', "formato"),
        ('{"A": [["B"]]}', "formato"),
        ('{"laberinto": "x"}', "formato"),
        ('{"tipo": "grafo", "grafo": {}}', "grafo"),
        ('{"grafo": {"A": 1}, "inicio": "A"}', "grafo"),
        # Laberintos con celdas que no son enteros, o sin filas.
        ('{"laberinto": []}', "vacía"),
        ('{"laberinto": [[]]}', "fila"),
        ('{"laberinto": [[0, true]]}', "celda"),
        ('{"laberinto": [[0, 1.5]]}', "celda"),
        ('{"laberinto": [[0, "1"]]}', "celda"),
        ('{"laberinto": [[0, null]]}', "celda"),
        # Optimización con campos que faltan o están mal formados.
        ('{"funcion_objetivo": "x", "objetivo": "max"}', "variables"),
        ('{"funcion_objetivo": "x", "variables": {"x": [1, 2]}}', "objetivo"),
        ('{"funcion_objetivo": "x", "objetivo": "maximo", "variables": {"x": [1, 2]}}', "objetivo"),
        ('{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1]}}', "variable"),
        ('{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1, "a"]}}', "variable"),
        (
            '{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1, 2]},'
            ' "parametros": {"poblacion": "mucho"}}',
            "poblacion",
        ),
        (
            '{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1, 2]},'
            ' "restricciones": "x < 3"}',
            "restricciones",
        ),
    ],
)
def test_entradas_invalidas_dan_un_error_concreto(texto, palabra):
    resultado = cargar_texto(texto)
    assert resultado.ok is False
    assert resultado.problema is None
    errores = _errores(resultado)
    assert len(errores) == 1
    assert palabra in errores[0].mensaje.lower()
    assert _sin_error_inesperado(resultado)


def test_campos_opcionales_invalidos_se_ignoran_con_advertencia():
    texto = (
        '{"grafo": {"A": ["B"], "B": []}, "dirigido": "si", '
        '"heuristica": [1], "posiciones": 3, "inicio": 1.5}'
    )
    resultado = cargar_texto(texto)
    assert resultado.ok
    problema = resultado.problema
    assert problema.dirigido is True  # calculado: A -> B no tiene inversa
    assert problema.heuristica is None
    assert problema.posiciones is None
    assert problema.inicio is None
    assert {i.ubicacion for i in _advertencias(resultado)} == {
        "dirigido", "heuristica", "posiciones", "inicio",
    }


def test_errores_con_tope_y_resumen():
    resultado = cargar_texto('{"A": [' + ",".join(["null"] * 50) + "]}")
    assert resultado.ok is False
    assert len(_errores(resultado)) == 20
    resumen = _advertencias(resultado)
    assert len(resumen) == 1
    assert "30 errores más" in resumen[0].mensaje

    costos = cargar_texto(
        "{\"A\": {" + ",".join(f'"k{i}": null' for i in range(50)) + "}}"
    )
    assert len(_errores(costos)) == 20
    assert "30 errores más" in _advertencias(costos)[0].mensaje


@pytest.mark.parametrize(
    "texto",
    [
        '{"A": [' + ",".join(["null"] * 10000) + "]}",
        "{\"A\": {" + ",".join(f'"k{i}": true' for i in range(10000)) + "}}",
    ],
    ids=["vecinos", "costos"],
)
def test_mensajes_de_error_se_construyen_solo_si_se_muestran(
    texto, monkeypatch
):
    """Un archivo hostil con millones de errores no debe formatear millones de mensajes."""
    llamadas = []
    original = cargador.resumir
    monkeypatch.setattr(
        cargador, "resumir", lambda *a, **k: llamadas.append(1) or original(*a, **k)
    )
    resultado = cargar_texto(texto)
    assert resultado.ok is False
    assert len(llamadas) <= 20


def test_parametros_desconocidos_dan_una_sola_advertencia():
    pares = ",".join(f'"k{i}": 1' for i in range(1000))
    texto = (
        '{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1, 2]},'
        ' "parametros": {"poblacion": 10, ' + pares + "}}"
    )
    resultado = cargar_texto(texto)
    assert resultado.ok
    assert resultado.problema.parametros.poblacion == 10
    assert len(resultado.incidencias) == 1
    assert resultado.incidencias[0].severidad == "advertencia"


def test_json_profundamente_anidado_dentro_de_un_objeto():
    texto = '{"A": ' + "[" * 100000 + "]" * 100000 + "}"
    resultado = cargar_texto(texto)
    assert resultado.ok is False
    assert len(_errores(resultado)) >= 1
    assert _sin_error_inesperado(resultado)


def test_ejemplos_listados_y_cargables_desde_cualquier_directorio(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    nombres = listar_ejemplos()
    assert nombres == sorted(nombres)
    assert set(nombres) >= {
        "grafo_lista.json", "grafo_costos.json", "grafo_costos_notas.json",
        "grafo_extendido.json", "arbol_dirigido.json", "laberinto_notas.json",
        "laberinto_clase.json", "optimizacion_funcion.json",
    }
    for nombre in nombres:  # los invalido_* fallan a propósito; el resto carga bien
        assert cargar_ejemplo(nombre).ok is (not nombre.startswith("invalido_")), nombre


@pytest.mark.parametrize("nombre", ["no_existe.json", "../README.md", "", "/etc/passwd"])
def test_cargar_ejemplo_inexistente(nombre):
    resultado = cargar_ejemplo(nombre)
    assert resultado.ok is False
    assert len(_errores(resultado)) == 1


# ---------------------------------------------------------------------------
# Formatos del manual del profesor (§4.4 y §4.5)
# ---------------------------------------------------------------------------

MANUAL_4_4 = (
    '{"tipo": "grafo", "dirigido": false,'
    ' "grafo": {"A": {"B": 2, "C": 4}, "B": {"A": 2, "C": 1}, "C": {"A": 4, "B": 1}},'
    ' "objetivo_heuristica": "C", "heuristica": {"A": 3, "B": 1, "C": 0}}'
)
MANUAL_4_5 = (
    '{"tipo": "optimizacion", "problema": "paisaje_discreto",'
    ' "dominio": {"min": 0, "max": 10, "paso": 1},'
    ' "valores_objetivo": [1, 3, 7, 9, 6, 4, 5, 8, 12, 10, 7]}'
)


def _paisaje(dominio='{"min": 0, "max": 10, "paso": 1}', valores="[1, 3, 7, 9, 6, 4, 5, 8, 12, 10, 7]", extra=""):
    return (
        '{"tipo": "optimizacion", "problema": "paisaje_discreto", '
        f'"dominio": {dominio}, "valores_objetivo": {valores}{extra}}}'
    )


def test_heuristica_formato_manual():
    resultado = cargar_texto(MANUAL_4_4)
    problema = resultado.problema
    assert resultado.ok and resultado.incidencias == []
    assert problema.heuristica == Heuristica("C", {"A": 3.0, "B": 1.0, "C": 0.0})
    assert problema.dirigido is False
    assert problema.direccion_declarada is True
    assert problema.ponderado is True


def test_heuristica_anidada_sigue_valida_y_no_declara_direccion_si_falta():
    resultado = cargar_ejemplo("grafo_extendido.json")
    assert resultado.problema.heuristica.objetivo == "H"
    sin_campo = cargar_texto('{"grafo": {"A": ["B"], "B": ["A"]}}')
    assert sin_campo.problema.direccion_declarada is False
    assert cargar_texto('{"A": ["B"], "B": ["A"]}').problema.direccion_declarada is False


def test_heuristica_plana_usa_objetivo_como_respaldo():
    texto = '{"grafo": {"A": {"B": 1}, "B": {}}, "objetivo": "B", "heuristica": {"A": 1, "B": 0}}'
    assert cargar_texto(texto).problema.heuristica == Heuristica("B", {"A": 1.0, "B": 0.0})


def test_heuristica_plana_sin_objetivo_se_ignora_con_advertencia():
    texto = '{"grafo": {"A": {"B": 1}, "B": {}}, "heuristica": {"A": 1, "B": 0}}'
    resultado = cargar_texto(texto)
    assert resultado.ok and resultado.problema.heuristica is None
    advertencias = _advertencias(resultado)
    assert len(advertencias) == 1 and "objetivo_heuristica" in advertencias[0].mensaje


def test_heuristica_con_objetivo_que_no_es_un_nodo_se_ignora_con_advertencia():
    texto = MANUAL_4_4.replace('"objetivo_heuristica": "C"', '"objetivo_heuristica": "Z"')
    resultado = cargar_texto(texto)
    assert resultado.ok and resultado.problema.heuristica is None
    assert any('"Z"' in a.mensaje for a in _advertencias(resultado))


@pytest.mark.parametrize("valor", ['"x"', "null", "true", "[1]"])
def test_heuristica_plana_con_valor_invalido_se_ignora(valor):
    texto = MANUAL_4_4.replace('"A": 3,', f'"A": {valor},')
    resultado = cargar_texto(texto)
    assert resultado.ok and resultado.problema.heuristica is None
    assert len(_advertencias(resultado)) == 1


def test_paisaje_manual():
    resultado = cargar_texto(MANUAL_4_5)
    problema = resultado.problema
    assert resultado.ok and resultado.incidencias == []
    assert isinstance(problema, ProblemaPaisaje)
    assert problema.estados == [float(x) for x in range(11)]
    assert problema.valores == [1.0, 3.0, 7.0, 9.0, 6.0, 4.0, 5.0, 8.0, 12.0, 10.0, 7.0]
    assert problema.objetivo == "max" and problema.n == 11
    assert (problema.parametros.poblacion, problema.parametros.generaciones) == (20, 40)
    assert detectar_formato(__import__("json").loads(MANUAL_4_5)) == "paisaje"


def test_paisaje_ejemplo_del_repositorio():
    assert isinstance(cargar_ejemplo("optimizacion_paisaje.json").problema, ProblemaPaisaje)
    assert isinstance(cargar_ejemplo("heuristica_manual.json").problema, ProblemaGrafo)


def test_paisaje_objetivo_y_parametros_opcionales():
    resultado = cargar_texto(_paisaje(extra=', "objetivo": "MIN", "parametros": {"poblacion": 8}'))
    assert resultado.problema.objetivo == "min"
    assert resultado.problema.parametros.poblacion == 8
    malo = cargar_texto(_paisaje(extra=', "objetivo": "alto"'))
    assert malo.ok is False and malo.incidencias[0].ubicacion == "objetivo"


def test_paisaje_sin_la_clave_problema_se_reconoce_por_su_forma():
    texto = '{"dominio": {"min": 0, "max": 2, "paso": 1}, "valores_objetivo": [1, 2, 3]}'
    assert isinstance(cargar_texto(texto).problema, ProblemaPaisaje)


def test_paisaje_paso_decimal_y_dominio_negativo():
    resultado = cargar_texto(_paisaje('{"min": 0, "max": 1, "paso": 0.25}', "[1, 2, 3, 4, 5]"))
    assert resultado.problema.estados == [0.0, 0.25, 0.5, 0.75, 1.0]
    negativo = cargar_texto(_paisaje('{"min": -2, "max": 0, "paso": 1}', "[1, 2, 3]"))
    assert negativo.problema.estados == [-2.0, -1.0, 0.0]
    # 0.1 + 0.1 + 0.1 no debe dejar un estado de más ni de menos
    decimal = cargar_texto(_paisaje('{"min": 0, "max": 0.3, "paso": 0.1}', "[1, 2, 3, 4]"))
    assert decimal.ok and decimal.problema.n == 4


def test_paisaje_longitud_incorrecta_dice_esperado_y_encontrado():
    resultado = cargar_texto(_paisaje(valores="[1, 3, 7, 9, 6, 4, 5, 8, 12, 10]"))
    assert resultado.ok is False
    error = _errores(resultado)[0]
    assert error.ubicacion == "valores_objetivo"
    assert "11" in error.mensaje and "10" in error.mensaje
    assert error.sugerencia


@pytest.mark.parametrize(
    "dominio, ubicacion",
    [
        ('{"min": 0, "max": 10, "paso": 0}', "dominio.paso"),
        ('{"min": 0, "max": 10, "paso": -1}', "dominio.paso"),
        ('{"min": 0, "max": 10, "paso": "uno"}', "dominio.paso"),
        ('{"min": 0, "max": 10, "paso": true}', "dominio.paso"),
        ('{"min": 10, "max": 0, "paso": 1}', "dominio"),
        ('{"min": 0, "max": 10}', "dominio.paso"),
        ('{"max": 10, "paso": 1}', "dominio.min"),
        ('{"min": 0, "paso": 1}', "dominio.max"),
        ('{"min": "a", "max": 10, "paso": 1}', "dominio.min"),
        ('[0, 10, 1]', "dominio"),
        ('null', "dominio"),
    ],
)
def test_paisaje_dominio_invalido(dominio, ubicacion):
    resultado = cargar_texto(_paisaje(dominio))
    assert resultado.ok is False and resultado.problema is None
    assert ubicacion in [i.ubicacion for i in _errores(resultado)]
    assert _sin_error_inesperado(resultado)


@pytest.mark.parametrize(
    "valores",
    ["[]", "{}", '"mucho"', "null", '[1, 3, "x", 9, 6, 4, 5, 8, 12, 10, 7]',
     "[1, 3, null, 9, 6, 4, 5, 8, 12, 10, 7]", "[1, 3, true, 9, 6, 4, 5, 8, 12, 10, 7]"],
)
def test_paisaje_valores_invalidos(valores):
    resultado = cargar_texto(_paisaje(valores=valores))
    assert resultado.ok is False
    assert all(i.ubicacion.startswith("valores_objetivo") for i in _errores(resultado))
    assert _sin_error_inesperado(resultado)


def test_paisaje_valor_fuera_de_rango_lo_rechaza_el_lector_del_archivo():
    resultado = cargar_texto(_paisaje(valores="[1, 3, 1e999, 9, 6, 4, 5, 8, 12, 10, 7]"))
    assert resultado.ok is False and resultado.problema is None


def test_paisaje_demasiados_estados_es_error_sin_construir_la_lista():
    resultado = cargar_texto(_paisaje('{"min": 0, "max": 1e12, "paso": 1}', "[1]"))
    assert resultado.ok is False
    assert "100" in _errores(resultado)[0].mensaje  # menciona el máximo permitido
    diminuto = cargar_texto(_paisaje('{"min": 0, "max": 1, "paso": 1e-300}', "[1]"))
    assert diminuto.ok is False


def test_paisaje_con_un_solo_estado_es_valido():
    resultado = cargar_texto(_paisaje('{"min": 5, "max": 5, "paso": 1}', "[3]"))
    assert resultado.ok and resultado.problema.n == 1


def test_tipo_arbol_declarado_que_no_lo_es_explica_por_que():
    ciclo = (
        '{"tipo": "arbol", "dirigido": false,'
        ' "grafo": {"A": ["B", "C"], "B": ["A", "C"], "C": ["B", "A"]}}'
    )
    resultado = cargar_texto(ciclo)
    assert resultado.ok is False
    assert "árbol" in _errores(resultado)[0].mensaje and "ciclo" in _errores(resultado)[0].mensaje
    dos_padres = '{"tipo": "arbol", "dirigido": true, "grafo": {"A": ["C"], "B": ["C"], "C": []}}'
    mensaje = _errores(cargar_texto(dos_padres))[0].mensaje
    assert "C" in mensaje and "padre" in mensaje
    separado = '{"tipo": "arbol", "dirigido": false, "grafo": {"A": ["B"], "B": ["A"], "C": []}}'
    assert "conexo" in _errores(cargar_texto(separado))[0].mensaje
    dos_raices = '{"tipo": "arbol", "dirigido": true, "grafo": {"A": [], "B": []}}'
    assert "raíz" in _errores(cargar_texto(dos_raices))[0].mensaje


def test_tipo_arbol_declarado_correcto_y_tipo_grafo_declarado():
    arbol = cargar_texto('{"tipo": "arbol", "dirigido": true, "grafo": {"A": ["B", "C"], "B": [], "C": []}}')
    assert arbol.ok and arbol.problema.tipo == "arbol"
    # declarar "grafo" no obliga a nada: el tipo se sigue detectando
    assert cargar_texto('{"tipo": "grafo", "grafo": {"A": ["B"], "B": ["A"]}}').ok


# --- laberinto: movimientos autorizados y costo por movimiento (manual) ---


def test_json_con_movimientos_y_costo():
    texto = (
        '{"laberinto": [[0, 0], [0, 0]], "inicio": [0, 0], "objetivo": [1, 1],'
        ' "movimientos": 8, "costo_movimiento": 2, "costo_diagonal": 3.5}'
    )
    resultado = cargar_texto(texto)
    assert resultado.ok and not _errores(resultado)
    problema = resultado.problema
    assert (problema.movimientos, problema.costo_movimiento, problema.costo_diagonal) == (8, 2.0, 3.5)
    assert problema.inicio == (0, 0) and problema.objetivo == (1, 1)
    assert detectar_formato({"laberinto": [[0, 1]], "movimientos": 8}) == "laberinto"


def test_json_sin_movimientos_usa_los_valores_de_clase():
    problema = cargar_texto('{"laberinto": [[0, 0]]}').problema
    assert (problema.movimientos, problema.costo_movimiento, problema.costo_diagonal) == (4, 1.0, None)


def test_movimientos_a_cuatro_se_acepta_igual_que_como_numero_entero_decimal():
    assert cargar_texto('{"laberinto": [[0]], "movimientos": 4}').problema.movimientos == 4
    assert cargar_texto('{"laberinto": [[0]], "movimientos": 8.0}').problema.movimientos == 8


@pytest.mark.parametrize(
    "extra, campo",
    [
        ('"movimientos": 6', "movimientos"),
        ('"movimientos": 0', "movimientos"),
        ('"movimientos": "8"', "movimientos"),
        ('"movimientos": true', "movimientos"),
        ('"movimientos": 4.5', "movimientos"),
        ('"movimientos": null', "movimientos"),
        ('"costo_movimiento": -1', "costo_movimiento"),
        ('"costo_movimiento": "2"', "costo_movimiento"),
        ('"costo_movimiento": true', "costo_movimiento"),
        ('"costo_movimiento": null', "costo_movimiento"),
        ('"movimientos": 8, "costo_diagonal": -0.5', "costo_diagonal"),
        ('"movimientos": 8, "costo_diagonal": "x"', "costo_diagonal"),
    ],
)
def test_costo_negativo_o_movimientos_invalidos_son_error(extra, campo):
    resultado = cargar_texto('{"laberinto": [[0, 0], [0, 0]], ' + extra + "}")
    assert resultado.ok is False and resultado.problema is None
    errores = _errores(resultado)
    assert errores and errores[0].ubicacion == campo


def test_costo_diagonal_con_cuatro_movimientos_se_ignora_con_aviso():
    resultado = cargar_texto('{"laberinto": [[0, 0]], "costo_diagonal": 2}')
    assert resultado.ok and resultado.problema.costo_diagonal is None
    assert [a.ubicacion for a in _advertencias(resultado)] == ["costo_diagonal"]


def test_un_costo_infinito_en_el_laberinto_no_se_acepta():
    # 1e999 lo rechaza ya el lector de archivos (no es un número finito).
    resultado = cargar_texto('{"laberinto": [[0, 0]], "costo_movimiento": 1e999}')
    assert resultado.ok is False and resultado.problema is None and _errores(resultado)


# ---------------------------------------------------------------------------
# "dirigido": false se cumple: las aristas escritas en un solo sentido se recorren en ambos
# ---------------------------------------------------------------------------

UNA_SOLA_VEZ = (
    '{"tipo": "grafo", "dirigido": false,'
    ' "grafo": {"A": {"B": 2, "C": 4}, "B": {"D": 3}, "C": {"D": 1}, "D": {}}}'
)


def test_dirigido_false_agrega_las_aristas_inversas_que_faltan():
    resultado = cargar_texto(UNA_SOLA_VEZ)
    problema = resultado.problema
    assert resultado.ok and resultado.incidencias == []
    assert problema.dirigido is False and problema.direccion_declarada is True
    assert problema.adyacencia["D"] == {"B": 3.0, "C": 1.0}
    assert problema.adyacencia["B"] == {"A": 2.0, "D": 3.0}
    assert problema.es_simetrico


def test_dirigido_false_con_costos_distintos_conserva_cada_costo_y_avisa():
    resultado = cargar_texto('{"dirigido": false, "grafo": {"A": {"B": 2}, "B": {"A": 5}}}')
    assert resultado.ok
    assert resultado.problema.adyacencia == {"A": {"B": 2.0}, "B": {"A": 5.0}}
    (aviso,) = _advertencias(resultado)
    assert "no dirigido" in aviso.mensaje and "A" in aviso.mensaje and "B" in aviso.mensaje
    assert "2" in aviso.mensaje and "5" in aviso.mensaje


def test_dirigido_false_arbol_con_cada_arista_una_vez_sigue_siendo_arbol():
    texto = '{"tipo": "arbol", "dirigido": false, "grafo": {"A": ["B", "C"], "B": [], "C": []}}'
    resultado = cargar_texto(texto)
    assert resultado.ok and resultado.problema.tipo == "arbol"
    assert resultado.problema.adyacencia["B"] == {"A": 1.0}


def test_dirigido_true_no_agrega_nada():
    resultado = cargar_texto(UNA_SOLA_VEZ.replace("false", "true"))
    assert resultado.problema.adyacencia["D"] == {}
