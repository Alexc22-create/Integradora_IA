"""Pruebas del parser seguro de expresiones de los problemas de optimización."""
import ast
import math
import random
import time
import warnings
from pathlib import Path

import pytest

from integradora.optimizacion import expresiones
from integradora.optimizacion.expresiones import (
    CONSTANTES_PERMITIDAS,
    FUNCIONES_PERMITIDAS,
    MAX_LONGITUD_EXPRESION,
    MAX_PROFUNDIDAD,
    NOMBRES_RESERVADOS,
    ErrorExpresion,
    compilar_funcion,
    compilar_restriccion,
    validar_nombre_variable,
)

# Una excepción de evaluación admitida: el algoritmo genético las atrapa y da
# al individuo el peor valor.
EXCEPCIONES_DE_EVALUACION = (OverflowError, ZeroDivisionError, ValueError)

# Palabras en inglés de los mensajes de Python: nunca deben llegar al usuario.
_INGLES = ("syntax", "invalid", "unexpected", "expected", "traceback", "error:")


def _evaluar(texto, variables=(), **valores):
    return compilar_funcion(texto, list(variables))(valores)


def _mensaje_de(texto, variables=("x",), compilar=compilar_funcion):
    """Mensaje del ``ErrorExpresion`` que lanza ``texto`` (falla si no lanza nada)."""
    with pytest.raises(ErrorExpresion) as info:
        compilar(texto, list(variables))
    return str(info.value)


def _es_mensaje_de_usuario(mensaje):
    assert mensaje.strip()
    assert len(mensaje) < 300, mensaje
    assert not any(palabra in mensaje.lower() for palabra in _INGLES), mensaje


# ---------------------------------------------------------------------------
# Pruebas del brief
# ---------------------------------------------------------------------------

def test_evalua_funcion():
    f = compilar_funcion("-(x - 3)**2 - (y + 1)**2 + 10", ["x", "y"])
    assert f({"x": 3, "y": -1}) == 10.0
    assert compilar_funcion("sin(pi/2)", [])({}) == 1.0
    assert compilar_funcion("max(x, 2)", ["x"])({"x": 5}) == 5.0
    assert compilar_funcion("max(x, 2)", ["x"])({"x": -5}) == 2.0
    assert compilar_funcion("sqrt(abs(x))", ["x"])({"x": -16}) == 4.0


@pytest.mark.parametrize(
    "texto",
    [
        "__import__('os').system('ls')",
        "x.__class__",
        "(lambda: 1)()",
        "open('f')",
        "x[0]",
        "z + 1",  # nombre no declarado
        '"a" * 10',
        "[1, 2]",
        "1+" * 250 + "1",  # 501 caracteres
    ],
)
def test_rechaza_codigo_peligroso(texto):
    with pytest.raises(ErrorExpresion):
        compilar_funcion(texto, ["x", "y"])
    with pytest.raises(ErrorExpresion):
        compilar_restriccion(texto + " <= 1", ["x", "y"])


def test_potencia_gigante_no_cuelga():
    inicio = time.perf_counter()
    with pytest.raises(OverflowError):
        compilar_funcion("10**10**10", [])({})
    assert time.perf_counter() - inicio < 1


def test_restricciones():
    r = compilar_restriccion("x + y <= 4", ["x", "y"])
    assert r({"x": 3, "y": 2}) == 1.0
    assert r({"x": 1, "y": 1}) == 0.0
    assert compilar_restriccion("x >= 2", ["x"])({"x": 1}) == 1.0
    with pytest.raises(ErrorExpresion):
        compilar_restriccion("1 < x < 3", ["x"])


# ---------------------------------------------------------------------------
# BN: contrato de evaluación (siempre un float finito o solo tres excepciones)
# ---------------------------------------------------------------------------

def test_el_resultado_es_float_incluso_con_enteros():
    resultado = compilar_funcion("x", ["x"])({"x": 3})
    assert type(resultado) is float and resultado == 3.0
    assert type(compilar_funcion("2", [])({})) is float
    assert type(compilar_funcion("7 // 2", [])({})) is float
    assert type(compilar_restriccion("x <= 4", ["x"])({"x": 1})) is float
    assert type(compilar_restriccion("x <= 4", ["x"])({"x": 9})) is float


@pytest.mark.parametrize(
    "texto, excepcion",
    [
        ("(-8)**0.5", ValueError),  # en Python puro daría un número complejo
        ("(-8)**(1/3)", ValueError),
        ("0**-1", ValueError),
        ("log(0)", ValueError),
        ("log(-1)", ValueError),
        ("sqrt(-1)", ValueError),
        ("exp(1000)", OverflowError),
        ("(x - 9)**0.5", ValueError),
        ("1/0", ZeroDivisionError),
        ("1//0", ZeroDivisionError),
        ("1%0", ZeroDivisionError),
        ("1/(x - x)", ZeroDivisionError),
        ("1e308 * 10", OverflowError),  # infinito intermedio
        ("1e308 + 1e308", OverflowError),
        ("1e308 // 1e-308", OverflowError),  # Python devuelve inf sin avisar
        ("1/(1e308 * 10)", OverflowError),  # no se "arregla" con 1/inf = 0
        ("min(1e308 * 10, 5)", OverflowError),
        ("(-x)**(1/3)", ValueError),
        ("tan(x) * 1e308 * 1e308", OverflowError),
        ("2 ** 10000", OverflowError),
    ],
)
def test_excepciones_de_evaluacion(texto, excepcion):
    f = compilar_funcion(texto, ["x"])  # compilar nunca lanza por el valor
    with pytest.raises(excepcion):
        f({"x": 1.0})


def test_entradas_no_finitas_se_rechazan_al_evaluar():
    f = compilar_funcion("x", ["x"])
    with pytest.raises(OverflowError):
        f({"x": math.inf})
    with pytest.raises(ValueError):
        f({"x": math.nan})
    g = compilar_funcion("x + 1", ["x"])
    with pytest.raises(OverflowError):
        g({"x": -math.inf})
    with pytest.raises(OverflowError):
        f({"x": 10**400})  # float(10**400) desborda


def test_operadores_y_funciones_permitidos():
    valores = {"x": 7.0, "y": 2.0}
    esperados = {
        "x + y": 9.0, "x - y": 5.0, "x * y": 14.0, "x / y": 3.5, "x // y": 3.0,
        "x % y": 1.0, "x ** y": 49.0, "-x": -7.0, "+x": 7.0, "-x ** 2": -49.0,
        "2 ** -1": 0.5, "2 ** 3 ** 2": 512.0, "(x + y) * 2": 18.0, "-7 % 3": 2.0,
        "abs(-x)": 7.0, "min(x, y)": 2.0, "min(x, y, 1)": 1.0, "max(x, y, 10)": 10.0,
        "sqrt(x - 3)": 2.0, "exp(0)": 1.0, "log(e)": 1.0, "cos(0)": 1.0,
        "sin(0)": 0.0, "tan(0)": 0.0, "pi": math.pi, "e": math.e, "0x10": 16.0,
        "1_000": 1000.0, "1e3": 1000.0, ".5": 0.5, "  x  ": 7.0,
    }
    for texto, esperado in esperados.items():
        assert _evaluar(texto, ["x", "y"], **valores) == pytest.approx(esperado), texto
    assert set(FUNCIONES_PERMITIDAS) == {
        "sin", "cos", "tan", "exp", "log", "sqrt", "abs", "min", "max"
    }
    assert set(CONSTANTES_PERMITIDAS) == {"pi", "e"}
    assert NOMBRES_RESERVADOS == set(FUNCIONES_PERMITIDAS) | set(CONSTANTES_PERMITIDAS)


def test_los_resultados_siguen_las_variables():
    f = compilar_funcion("x * y", ["x", "y"])
    assert f({"x": 2, "y": 3}) == 6.0
    assert f({"x": 4, "y": 5, "otra": 99}) == 20.0  # sobran claves: se ignoran


# ---------------------------------------------------------------------------
# BO: lista blanca exacta
# ---------------------------------------------------------------------------

_NO_ADMITIDOS = [
    ("x.real", "atributos"),
    ("x[0]", "corchetes"),
    ("x[0:1]", "corchetes"),
    ("(lambda: 1)()", "lambda"),
    ("1 if x else 2", "if/else"),
    ("x and 1", "and/or"),
    ("x or 1", "and/or"),
    ("f'{x}'", "f-strings"),
    ("sin(*x)", "desempaquetar"),
    ("sin(x=1)", "posicionales"),
    ("sin(**x)", "posicionales"),
    ("{1: 2}", "diccionarios"),
    ("{1, 2}", "conjuntos"),
    ("1, 2", "tuplas"),
    ("[1, 2]", "listas"),
    ("[i for i in x]", "comprensiones"),
    ("(i for i in x)", "comprensiones"),
    ("(y := 1)", ":="),
    ("'a'", "texto"),
    ("b'a'", "texto"),
    ("None", "none"),
    ("True", "true"),
    ("False", "false"),
    ("1j", "complejo"),
    ("...", "puntos suspensivos"),
    ("not x", "not"),
    ("~x", "~"),
    ("x & 1", "&"),
    ("x | 1", "|"),
    ("x << 1", "<<"),
    ("x >> 1", ">>"),
    ("x @ x", "@"),
    ("x < 1", "comparaci"),  # en la función objetivo no hay comparaciones
    ("sin(x < 1)", "comparaci"),
    ("x if", ""),  # sintaxis rota
    ("await x", ""),
    ("yield x", ""),
    ("print(x)", "print"),
    ("float(x)", "float"),
    ("__import__('os')", "__import__"),
    ("x(2)", "variable"),
    ("sin", "función"),
    ("sin.__call__(x)", "atributos"),
    ("sin(x)(x)", "nombre"),
    ("z", "z"),
    ("__builtins__", "__builtins__"),
]


@pytest.mark.parametrize("texto, fragmento", _NO_ADMITIDOS)
def test_rechaza_nodos_fuera_de_la_lista_blanca(texto, fragmento):
    mensaje = _mensaje_de(texto)
    _es_mensaje_de_usuario(mensaje)
    assert fragmento in mensaje.lower()


def test_la_potencia_con_circunflejo_explica_que_es_doble_asterisco():
    mensaje = _mensaje_de("x^2")
    _es_mensaje_de_usuario(mensaje)
    assert "**" in mensaje and "^" in mensaje


@pytest.mark.parametrize(
    "texto",
    ["sin()", "sin(x, 1)", "cos(1, 2)", "exp()", "log(1, 2)", "sqrt(1, 2)",
     "abs()", "abs(1, 2)", "min(x)", "min()", "max(x)", "max()"],
)
def test_aridad_de_las_funciones(texto):
    mensaje = _mensaje_de(texto)
    _es_mensaje_de_usuario(mensaje)
    assert "argumento" in mensaje


@pytest.mark.parametrize(
    "texto",
    ["1e999", "-1e999", "1" + "0" * 400, "x + 1e999", "sin(1" + "0" * 400 + ")"],
)
def test_constantes_no_finitas_o_gigantes_son_error_de_expresion(texto):
    # float(10**400) lanza OverflowError y 1e999 es infinito: ninguna llega al evaluador.
    _es_mensaje_de_usuario(_mensaje_de(texto))


def test_las_constantes_enteras_se_convierten_a_float():
    assert compilar_funcion("3", [])({}) == 3.0
    assert type(compilar_funcion("10 ** 2", [])({})) is float
    assert compilar_funcion("9" * 300 + " * 0", [])({}) == 0.0  # entero grande pero finito


def test_las_funciones_no_se_pueden_nombrar_sin_llamarlas_ni_pasarlas():
    for texto in ("sin + 1", "max", "abs(sin)", "min(x, max)"):
        _es_mensaje_de_usuario(_mensaje_de(texto))


# ---------------------------------------------------------------------------
# BP: nombres de variables reservados o inválidos
# ---------------------------------------------------------------------------

_NOMBRES_INVALIDOS = [
    "sin", "cos", "tan", "exp", "log", "sqrt", "abs", "min", "max", "pi", "e",  # reservados
    "class", "if", "lambda", "None", "True", "for", "import",  # palabras de Python
    "2x", "x y", "x-y", "", " ", "x.y", "x+1", "ñ ñ", "x²", "$x", "x\n",  # no son identificadores
    "ﬁ", "ª",  # el parser los normaliza a otro nombre ("fi", "a")
    5, None, b"x",  # ni siquiera son texto
]


@pytest.mark.parametrize("nombre", _NOMBRES_INVALIDOS, ids=repr)
def test_nombres_de_variable_invalidos(nombre):
    with pytest.raises(ErrorExpresion) as info:
        validar_nombre_variable(nombre)
    _es_mensaje_de_usuario(str(info.value))
    for compilar in (compilar_funcion, compilar_restriccion):
        texto = "1" if compilar is compilar_funcion else "1 <= 2"
        with pytest.raises(ErrorExpresion):
            compilar(texto, ["x", nombre])  # aunque la expresión no use la variable


@pytest.mark.parametrize("nombre", ["x", "y2", "_a", "ñandú", "variable_larga", "X", "pi2", "sen", "E"])
def test_nombres_de_variable_validos(nombre):
    validar_nombre_variable(nombre)  # no lanza
    assert compilar_funcion(nombre, [nombre])({nombre: 4}) == 4.0


@pytest.mark.parametrize("nombre", ["v" * 400 + "-", "\ud800" * 400, "x y " * 100])
def test_nombres_de_variable_con_texto_larguisimo_dan_mensaje_corto(nombre):
    mensaje = _mensaje_de("1", variables=[nombre])
    _es_mensaje_de_usuario(mensaje)
    mensaje.encode("utf-8")
    assert nombre[:60] not in mensaje


# ---------------------------------------------------------------------------
# BQ: entradas hostiles
# ---------------------------------------------------------------------------

_HOSTILES = [
    "", "   ", "\t \n", None, 5, 1.5, b"x", ["x"], ("x",), {"x": 1},
    "x\ny", "(x\n+ 1)", "x\r+1", "x\x00", "\x00", "\ud800", "x + \ud800",
    "−x", "3 − x", "x²", "x² + 1", "2x", "x = 3", "x +", "(", ")", "((x)", "x y",
    "1..2", "0_7", "@", "$x", "x;y", "x,", "x:", "'", '"', "\\", "x \\", "`x`",
    "😀", "x + 😀", "a" * 400 + " +", "b" * 450, "(" * 300, ")" * 300,
    "-" * 499 + "x", "x" + " " * 600, "1+" * 250 + "1", "0" * 501,
    "x if x else", "lambda", "x ** ** 2", "x // // 2", "* x", "x ) (",
]


@pytest.mark.parametrize("texto", _HOSTILES, ids=lambda t: repr(t)[:25])
def test_entradas_hostiles_dan_error_de_expresion_corto(texto):
    for compilar in (compilar_funcion, compilar_restriccion):
        with pytest.raises(ErrorExpresion) as info:
            compilar(texto, ["x"])
        mensaje = str(info.value)
        _es_mensaje_de_usuario(mensaje)
        mensaje.encode("utf-8")  # se puede mostrar aunque la entrada traiga sustitutos
        if isinstance(texto, str) and len(texto) > 100:
            assert texto[:100] not in mensaje  # nunca se copia la entrada completa


@pytest.mark.parametrize("texto", ["1if x else 2", "0x1for x in y", "1or 2", '"\\d"', "2x"])
def test_analizar_texto_raro_no_deja_escapar_avisos(texto):
    # ast.parse avisa (DeprecationWarning) de literales como "1if": ese ruido no debe
    # llegar a la consola de Streamlit ni a las pruebas; el resultado es un ErrorExpresion.
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        with pytest.raises(ErrorExpresion):
            compilar_funcion(texto, ["x", "y"])
    assert [str(aviso.message) for aviso in avisos] == []


def test_los_mensajes_de_sintaxis_senalan_el_caracter_raro():
    assert "−" in _mensaje_de("3 − x") and "U+2212" in _mensaje_de("3 − x")
    assert "²" in _mensaje_de("x²")


def test_longitud_maxima():
    en_el_limite = "1." + "0" * (MAX_LONGITUD_EXPRESION - 2)
    assert len(en_el_limite) == MAX_LONGITUD_EXPRESION == 500
    assert compilar_funcion(en_el_limite, [])({}) == 1.0
    assert compilar_funcion("x" + " " * 499, ["x"])({"x": 2}) == 2.0
    mensaje = _mensaje_de(en_el_limite + "0")
    assert "500" in mensaje and "501" in mensaje


def test_la_longitud_se_comprueba_antes_de_analizar(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("ast.parse no debe llamarse con un texto demasiado largo")

    monkeypatch.setattr(expresiones.ast, "parse", prohibido)
    with pytest.raises(ErrorExpresion):
        compilar_funcion("x" * (MAX_LONGITUD_EXPRESION + 1), ["x"])


def test_los_espacios_de_los_extremos_se_ignoran():
    assert compilar_funcion("  \t x + 1 \n", ["x"])({"x": 1}) == 2.0
    assert compilar_restriccion("  x <= 1  ", ["x"])({"x": 3}) == 2.0


@pytest.mark.parametrize("error_del_analizador", [RecursionError, MemoryError, ValueError, SyntaxError])
def test_los_fallos_del_analizador_son_error_de_expresion(monkeypatch, error_del_analizador):
    def falla(*args, **kwargs):
        raise error_del_analizador("fallo interno en inglés")

    monkeypatch.setattr(expresiones.ast, "parse", falla)
    mensaje = _mensaje_de("x + 1")
    _es_mensaje_de_usuario(mensaje)
    assert "fallo interno" not in mensaje


def test_profundidad_maxima():
    assert MAX_PROFUNDIDAD == 100
    assert compilar_funcion("-" * 99 + "x", ["x"])({"x": 2}) == -2.0  # 100 niveles
    mensaje = _mensaje_de("-" * 100 + "x")  # 101 niveles
    _es_mensaje_de_usuario(mensaje)
    assert "100" in mensaje
    assert compilar_funcion("sin(" * 99 + "1" + ")" * 99, [])({}) == pytest.approx(
        _seno_anidado(99)
    )
    # Los paréntesis que solo agrupan no añaden niveles; los de una llamada o un
    # signo sí (con 5 caracteres por llamada, 101 niveles no caben en 500).
    _es_mensaje_de_usuario(_mensaje_de("-(" * 100 + "x" + ")" * 100))
    assert compilar_funcion("-(" * 99 + "x" + ")" * 99, ["x"])({"x": 1}) == -1.0
    assert compilar_funcion("(" * 150 + "x" + ")" * 150, ["x"])({"x": 5}) == 5.0


def _seno_anidado(veces):
    valor = 1.0
    for _ in range(veces):
        valor = math.sin(valor)
    return valor


def test_suma_de_muchos_terminos():
    cien = "+".join(["x"] * 100)
    assert compilar_funcion(cien, ["x"])({"x": 1}) == 100.0
    mensaje = _mensaje_de("+".join(["x"] * 101))
    _es_mensaje_de_usuario(mensaje)
    assert "términos" in mensaje and "100" in mensaje
    _es_mensaje_de_usuario(_mensaje_de("+".join(["x"] * 249)))


def test_el_analisis_de_entradas_enormes_es_rapido():
    inicio = time.perf_counter()
    for texto in ("-" * 499 + "x", "(" * 300, "+".join(["x"] * 249), "x" * 500,
                  "sin(" * 120 + "x" + ")" * 120):
        with pytest.raises(ErrorExpresion):
            compilar_funcion(texto, ["x"])
    assert time.perf_counter() - inicio < 1


# ---------------------------------------------------------------------------
# BR: restricciones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "texto, x, esperado",
    [
        ("x <= 2", 5, 3.0), ("x <= 2", 2, 0.0), ("x <= 2", -1, 0.0),
        ("x >= 2", 1, 1.0), ("x >= 2", 2, 0.0), ("x >= 2", 9, 0.0),
        ("x == 2", 5, 3.0), ("x == 2", -1, 3.0), ("x == 2", 2, 0.0),
        # < y > se comportan como <= y >=: la penalización es continua.
        ("x < 2", 5, 3.0), ("x < 2", 2, 0.0), ("x < 2", 1, 0.0),
        ("x > 2", 1, 1.0), ("x > 2", 2, 0.0), ("x > 2", 3, 0.0),
        ("2 >= x", 5, 3.0), ("x*x <= 2*x", 3, 3.0), ("1 <= 2", 0, 0.0),
    ],
)
def test_violacion_de_las_restricciones(texto, x, esperado):
    violacion = compilar_restriccion(texto, ["x"])({"x": x})
    assert violacion == esperado
    assert type(violacion) is float
    assert math.copysign(1.0, violacion) == 1.0  # nunca -0.0


def test_restricciones_mal_escritas():
    for texto, fragmento in [
        ("x + 1", "comparaci"),  # sin comparación
        ("1 < x < 3", "encadenar"),
        ("x <= y <= 3", "encadenar"),
        ("x != 1", "!="),
        ("x in y", "in"),
        ("x is 1", "is"),
        ("x <= 1 and y <= 2", "and/or"),
        ("(x < 1) <= 2", "comparaci"),
        ("x <= (y < 2)", "comparaci"),
        ("sin(x <= 1)", "comparaci"),
        ("x <= z", "z"),
        ("x <=", ""),
        ("<= 1", ""),
        ("x = 1", ""),
        ("x <> 1", ""),
        ("x =< 1", ""),
    ]:
        mensaje = _mensaje_de(texto, variables=("x", "y"), compilar=compilar_restriccion)
        _es_mensaje_de_usuario(mensaje)
        assert fragmento in mensaje.lower(), texto


def test_la_restriccion_hereda_el_contrato_de_evaluacion():
    desborda = compilar_restriccion("x * 1e308 <= 0", ["x"])
    with pytest.raises(OverflowError):
        desborda({"x": 10.0})
    with pytest.raises(ZeroDivisionError):
        compilar_restriccion("1/x <= 1", ["x"])({"x": 0.0})
    with pytest.raises(ValueError):
        compilar_restriccion("sqrt(x) >= 1", ["x"])({"x": -1.0})
    with pytest.raises(OverflowError):  # la resta de los dos lados desborda
        compilar_restriccion("1e308 <= -1e308", [])({})


# ---------------------------------------------------------------------------
# BT: aislamiento del módulo
# ---------------------------------------------------------------------------

def test_el_modulo_no_importa_datos_ni_evalua_texto():
    fuente = Path(expresiones.__file__).read_text(encoding="utf-8")
    arbol = ast.parse(fuente)
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.ImportFrom):
            assert not (nodo.module or "").startswith("integradora"), nodo.module
        if isinstance(nodo, ast.Import):
            assert not any(a.name.startswith("integradora") for a in nodo.names)
        if isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name):
            assert nodo.func.id not in {"eval", "exec", "compile", "__import__"}


# ---------------------------------------------------------------------------
# BU: fuzzing con semilla
# ---------------------------------------------------------------------------

_FICHAS = [
    "x", "y", "z", "1", "2.5", "0", "1e308", "1e-308", "1e999", "7", "pi", "e",
    "+", "-", "*", "/", "//", "%", "**", "^", "&", "(", ")", "(", ")", ",",
    "sin", "cos", "tan", "exp", "log", "sqrt", "abs", "min", "max", "print",
    "<=", ">=", "<", ">", "==", "!=", "=", "and", "not", "if", "else", "in", "is",
    "[", "]", "{", "}", ".", ":", "'a'", "lambda", "1j", "True", "None", "−", "²",
    "__import__", "**", "-", "(", ")",
]
_CARACTERES = "xy0123456789+-*/%()., <>=!^&|~[]{}:;'\"\\#@$?_é−²\n\t"
_SEMILLAS_VALIDAS = [
    "-(x - 3)**2 - (y + 1)**2 + 10", "sin(x) * cos(y)", "max(x, y, 2) / (1 + abs(x))",
    "exp(-x**2) + sqrt(abs(y))", "x**y", "log(x + 2) - pi", "(x // 2) % 3 + e",
    "x + y <= 4", "x * y >= 1", "x**2 + y**2 == 1", "min(x, y) < 2*e",
]
_VALORES_EXTREMOS = (0.0, -1.0, 1e308, 1e-308)


def _arbol_aleatorio(rng, nivel):
    """Expresión sintácticamente válida (casi siempre dentro de la lista blanca)."""
    if nivel == 0 or rng.random() < 0.25:
        return rng.choice(["x", "y", "1", "2", "0", "0.5", "1e308", "1e-308", "pi", "e", "10"])
    azar = rng.random()
    if azar < 0.5:
        op = rng.choice(["+", "-", "*", "/", "//", "%", "**"])
        return f"({_arbol_aleatorio(rng, nivel - 1)} {op} {_arbol_aleatorio(rng, nivel - 1)})"
    if azar < 0.6:
        return f"{rng.choice(['-', '+'])}{_arbol_aleatorio(rng, nivel - 1)}"
    nombre = rng.choice(["sin", "cos", "tan", "exp", "log", "sqrt", "abs", "min", "max"])
    argumentos = rng.randint(2, 3) if nombre in ("min", "max") else 1
    return f"{nombre}({', '.join(_arbol_aleatorio(rng, nivel - 1) for _ in range(argumentos))})"


def _mutar(rng, texto):
    for _ in range(rng.randint(1, 3)):
        if not texto:
            texto = rng.choice(_SEMILLAS_VALIDAS)
        posicion = rng.randrange(len(texto))
        operacion = rng.randrange(5)
        if operacion == 0:
            texto = texto[:posicion] + texto[posicion + 1:]
        elif operacion == 1:
            texto = texto[:posicion] + rng.choice(_CARACTERES) + texto[posicion:]
        elif operacion == 2:
            texto = texto[:posicion] + rng.choice(_CARACTERES) + texto[posicion + 1:]
        elif operacion == 3:
            otra = rng.randrange(len(texto))
            letras = list(texto)
            letras[posicion], letras[otra] = letras[otra], letras[posicion]
            texto = "".join(letras)
        else:
            texto = texto + texto[posicion:posicion + rng.randint(1, 15)]
    return texto


def _casos_del_fuzz(rng, cantidad):
    for numero in range(cantidad):
        tipo = numero % 4
        if tipo == 0:
            yield " ".join(rng.choice(_FICHAS) for _ in range(rng.randint(1, 12)))
        elif tipo == 1:
            yield "".join(rng.choice(_FICHAS) for _ in range(rng.randint(1, 12)))
        elif tipo == 2:
            yield _mutar(rng, rng.choice(_SEMILLAS_VALIDAS))
        else:
            izquierda = _arbol_aleatorio(rng, rng.randint(1, 4))
            if rng.random() < 0.5:
                yield izquierda
            else:
                yield f"{izquierda} {rng.choice(['<=', '>=', '<', '>', '=='])} {_arbol_aleatorio(rng, 2)}"


def _evaluar_con_extremos(evaluador, resumen):
    for x in _VALORES_EXTREMOS:
        for y in _VALORES_EXTREMOS:
            try:
                valor = evaluador({"x": x, "y": y})
            except EXCEPCIONES_DE_EVALUACION as exc:
                resumen[type(exc).__name__] += 1
                continue
            assert type(valor) is float and math.isfinite(valor), (x, y, valor)
            resumen["finito"] += 1


def test_fuzz_con_semilla_solo_lanza_los_errores_previstos():
    rng = random.Random(2024)
    casos = list(_casos_del_fuzz(rng, 2400))
    assert len(casos) >= 2000
    resumen = {"rechazados": 0, "finito": 0, "OverflowError": 0, "ZeroDivisionError": 0,
               "ValueError": 0, "compilados": 0}
    inicio = time.perf_counter()
    for texto in casos:
        for compilar in (compilar_funcion, compilar_restriccion):
            try:
                evaluador = compilar(texto, ["x", "y"])
            except ErrorExpresion as exc:
                _es_mensaje_de_usuario(str(exc))
                resumen["rechazados"] += 1
                continue
            resumen["compilados"] += 1
            _evaluar_con_extremos(evaluador, resumen)
    assert time.perf_counter() - inicio < 3
    # El fuzz no es vacuo: compila, rechaza y llega a las tres excepciones.
    assert resumen["compilados"] >= 500, resumen
    assert resumen["rechazados"] >= 2000, resumen
    assert resumen["finito"] >= 1000, resumen
    for excepcion in ("OverflowError", "ZeroDivisionError", "ValueError"):
        assert resumen[excepcion] >= 20, resumen
