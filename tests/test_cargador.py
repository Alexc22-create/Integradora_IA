"""Pruebas del cargador de JSON: formatos, normalización y entradas hostiles."""
import pytest

from integradora.datos.cargador import (
    cargar_archivo,
    cargar_ejemplo,
    cargar_texto,
    detectar_formato,
    listar_ejemplos,
)
from integradora.datos.modelos import (
    Heuristica,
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


def test_vecino_inexistente_se_crea_como_nodo_sin_salidas():
    resultado = cargar_texto('{"A":["Z"]}')
    assert resultado.ok
    assert resultado.problema.adyacencia == {"A": {"Z": 1.0}, "Z": {}}
    assert len(_advertencias(resultado)) == 1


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
    "texto",
    [
        "{}",
        '{"A": 1}',
        '{"A": ["B"], "B": {"A": 1}}',
        '{"A": [["B"]]}',
        '{"A": {"B": "2"}}',
        '{"A": {"B": true}}',
        '{"A": {"B": null}}',
        '{"A": {"B": ' + "9" * 400 + "}}",
        '{"A": {"B": ' + "9" * 5000 + "}}",
        '{"A": [null]}',
        '{"A": [1.5]}',
        '{"laberinto": []}',
        '{"laberinto": [[]]}',
        '{"laberinto": "x"}',
        '{"laberinto": [[0, true]]}',
        '{"laberinto": [[0, 1.5]]}',
        '{"funcion_objetivo": "x", "objetivo": "max"}',
        '{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1]}}',
        '{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1, "a"]}}',
        '{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1, 2]},'
        ' "parametros": {"poblacion": "mucho"}}',
        '{"funcion_objetivo": "x", "objetivo": "max", "variables": {"x": [1, 2]},'
        ' "restricciones": "x < 3"}',
        '{"tipo": "grafo", "grafo": {}}',
        '{"grafo": {"A": 1}, "inicio": "A"}',
        '{"grafo": {"A": ["B"]}, "dirigido": "si", "heuristica": [1], "posiciones": 3}',
    ],
)
def test_json_inesperado_no_lanza(texto):
    resultado = cargar_texto(texto)
    assert _sin_error_inesperado(resultado)
    assert resultado.problema is not None or len(_errores(resultado)) >= 1
    assert resultado.ok == (resultado.problema is not None and not _errores(resultado))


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
    for nombre in nombres:
        assert cargar_ejemplo(nombre).ok, nombre


@pytest.mark.parametrize("nombre", ["no_existe.json", "../README.md", "", "/etc/passwd"])
def test_cargar_ejemplo_inexistente(nombre):
    resultado = cargar_ejemplo(nombre)
    assert resultado.ok is False
    assert len(_errores(resultado)) == 1
