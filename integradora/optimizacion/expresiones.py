"""Expresiones matemáticas seguras para los problemas de optimización.

La función objetivo y las restricciones llegan en un archivo que nadie ha
revisado: su texto **nunca** se pasa a ``eval``, ``exec`` ni ``compile``. Se
analiza con ``ast.parse(mode="eval")``, se recorre con una lista blanca de
nodos y se convierte en un árbol de funciones de Python que solo sabe hacer
aritmética con ``float``.

Lista blanca:

* operadores binarios ``+ - * / // % **`` y unarios ``+ -``;
* números (``int`` o ``float`` finitos, que se convierten a ``float``);
* las variables declaradas y las constantes ``pi`` y ``e``;
* llamadas, solo por su nombre y con argumentos posicionales, a ``sin cos tan
  exp log sqrt abs`` (un argumento) y a ``min max`` (dos o más).

Todo lo demás (atributos, índices, ``lambda``, comparaciones dentro de una
función, textos, ``^``...) es un ``ErrorExpresion`` con un mensaje en español.
También lo es un texto vacío, de más de ``MAX_LONGITUD_EXPRESION`` caracteres,
con saltos de línea o caracteres que no se pueden guardar, o con más de
``MAX_PROFUNDIDAD`` niveles (un signo, una llamada o un término de una suma
cuentan uno cada uno), así que ninguna entrada puede agotar la pila.

Contrato de evaluación: una expresión compilada, evaluada con un mapa que trae
todas las variables, devuelve **siempre un ``float`` finito** o lanza solo
``OverflowError``, ``ZeroDivisionError`` o ``ValueError``; nunca un número
complejo, ``TypeError`` ni ``KeyError``. Para cumplirlo la potencia usa
``math.pow`` (``(-8.0)**0.5`` en Python daría un complejo) y cada operación
comprueba que su resultado sea finito: un ``inf`` intermedio no puede
"arreglarse" después (``1/inf``). Quien evalúa, como el algoritmo genético,
atrapa esas tres excepciones y le da al individuo el peor valor.

Este módulo no importa nada de ``integradora.datos``: es el validador quien
depende de él.
"""
import ast
import keyword
import math
import operator
import unicodedata
import warnings
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

MAX_LONGITUD_EXPRESION = 500
MAX_PROFUNDIDAD = 100

FUNCIONES_PERMITIDAS: Mapping[str, Callable[..., float]] = MappingProxyType(
    {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "exp": math.exp,
        "log": math.log,
        "sqrt": math.sqrt,
        "abs": abs,
        "min": min,
        "max": max,
    }
)
CONSTANTES_PERMITIDAS: Mapping[str, float] = MappingProxyType({"pi": math.pi, "e": math.e})
NOMBRES_RESERVADOS = frozenset(FUNCIONES_PERMITIDAS) | frozenset(CONSTANTES_PERMITIDAS)

Evaluador = Callable[[Mapping[str, float]], float]

_FUNCIONES_VARIADAS = frozenset({"min", "max"})  # reciben dos o más argumentos
_LISTA_FUNCIONES = ", ".join(FUNCIONES_PERMITIDAS)
_LISTA_RESERVADOS = ", ".join((*FUNCIONES_PERMITIDAS, *CONSTANTES_PERMITIDAS))

_BINARIOS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: math.pow,
}
_BINARIOS_RECHAZADOS = {
    ast.BitAnd: "&", ast.BitOr: "|", ast.LShift: "<<", ast.RShift: ">>", ast.MatMult: "@",
}
_UNARIOS_RECHAZADOS = {ast.Not: "not", ast.Invert: "~"}
_COMPARACIONES_RECHAZADAS = {
    ast.NotEq: "!=", ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not",
}

# Cómo se nombra, en el mensaje, cada construcción de Python fuera de la lista blanca.
_NO_ADMITIDOS = {
    ast.Attribute: "el acceso a atributos con punto (como x.y)",
    ast.Subscript: "los índices o cortes con corchetes (como x[0])",
    ast.Lambda: "las funciones lambda",
    ast.IfExp: "los condicionales if/else",
    ast.BoolOp: "los operadores and/or (escribe una restricción por cada condición)",
    ast.Compare: "una comparación en este lugar (cada restricción tiene una sola, "
    "fuera de las funciones)",
    ast.JoinedStr: "los textos con formato (f-strings)",
    ast.Starred: "desempaquetar con * o **",
    ast.NamedExpr: "la asignación con :=",
    ast.Tuple: "las tuplas ni los valores separados por comas",
    ast.List: "las listas",
    ast.Dict: "los diccionarios",
    ast.Set: "los conjuntos",
    ast.ListComp: "las comprensiones (como [i for i in x])",
    ast.SetComp: "las comprensiones (como [i for i in x])",
    ast.DictComp: "las comprensiones (como [i for i in x])",
    ast.GeneratorExp: "las comprensiones (como [i for i in x])",
    ast.Await: "await",
    ast.Yield: "yield",
    ast.YieldFrom: "yield",
}


class ErrorExpresion(ValueError):
    """La expresión (o el nombre de una variable) no es válida; el mensaje está en español."""


def _citar(valor: object, largo: int = 30) -> str:
    """Texto entre comillas, acortado y con los caracteres no codificables escapados."""
    texto = str(valor)
    corto = texto[:largo] + ("…" if len(texto) > largo else "")
    return '"' + corto.encode("utf-8", "backslashreplace").decode("utf-8") + '"'


def _argumentos(cantidad: int) -> str:
    return f"{cantidad} argumento" + ("" if cantidad == 1 else "s")


def _finito(valor: float) -> float:
    """El valor si es finito; ``OverflowError`` para ±inf y ``ValueError`` para NaN."""
    if math.isfinite(valor):
        return valor
    if math.isnan(valor):
        raise ValueError("el resultado no es un número (NaN)")
    raise OverflowError("el resultado se sale del rango de los números decimales")


# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

def validar_nombre_variable(nombre: object) -> None:
    """Lanza ``ErrorExpresion`` si ``nombre`` no puede ser una variable de decisión.

    Debe ser un identificador, no una palabra reservada de Python, no llamarse
    como una función o constante de las expresiones (``sin``, ``pi``, ``e``...)
    y no cambiar al normalizarse (``ﬁ`` se leería como ``fi``).
    """
    if not isinstance(nombre, str):
        raise ErrorExpresion("El nombre de una variable debe ser un texto.")
    cita = _citar(nombre, 20)
    if not nombre.isidentifier():
        motivo = (
            "debe empezar con una letra o _ y tener solo letras, números o _ "
            "(sin espacios ni símbolos)"
        )
    elif keyword.iskeyword(nombre):
        motivo = "es una palabra reservada de Python"
    elif nombre in NOMBRES_RESERVADOS:
        motivo = f"ya es una función o constante de las expresiones ({_LISTA_RESERVADOS})"
    elif unicodedata.normalize("NFKC", nombre) != nombre:
        motivo = "tiene caracteres que Python cambia por otros al leerlos (como las ligaduras)"
    else:
        return
    raise ErrorExpresion(f"El nombre de variable {cita} no es válido: {motivo}.")


def _nombres_declarados(variables: Sequence[str]) -> frozenset[str]:
    try:
        nombres = tuple(dict.fromkeys(variables))
    except TypeError:
        raise ErrorExpresion("Las variables deben ser una lista de nombres.") from None
    for nombre in nombres:
        validar_nombre_variable(nombre)
    return frozenset(nombres)


# ---------------------------------------------------------------------------
# Análisis del texto
# ---------------------------------------------------------------------------

def _mensaje_de_sintaxis(texto: str, error: SyntaxError) -> str:
    """Mensaje en español para un ``SyntaxError`` (nunca el texto en inglés de Python)."""
    # Lo más común al copiar de Word o de un PDF: un menos o un exponente "bonitos".
    raro = next((c for c in texto if ord(c) > 127 and not f"a{c}".isidentifier()), None)
    if raro is not None:
        return (
            f'El carácter "{raro}" (U+{ord(raro):04X}) no se puede usar en una expresión: '
            "escribe los operadores con símbolos normales (+ - * / **) y la potencia como **."
        )
    posicion = error.offset
    donde = f" cerca de la posición {posicion}" if isinstance(posicion, int) and posicion > 0 else ""
    return f"La expresión no está bien escrita{donde}: revisa los paréntesis, los operadores y las comas."


def _analizar(texto: object, variables: Sequence[str]) -> tuple[ast.expr, frozenset[str]]:
    """Comprueba las variables y el texto y devuelve el árbol del texto y las variables."""
    nombres = _nombres_declarados(variables)
    if not isinstance(texto, str):
        raise ErrorExpresion("La expresión debe ser un texto.")
    if len(texto) > MAX_LONGITUD_EXPRESION:  # antes de analizar: el parser no ve entradas enormes
        raise ErrorExpresion(
            f"La expresión tiene {len(texto)} caracteres y el máximo permitido es "
            f"{MAX_LONGITUD_EXPRESION}."
        )
    texto = texto.strip()
    if not texto:
        raise ErrorExpresion("La expresión está vacía.")
    try:
        texto.encode("utf-8")
    except UnicodeEncodeError:
        raise ErrorExpresion(
            "La expresión tiene un carácter que no se puede guardar como texto (UTF-8)."
        ) from None
    if "\x00" in texto:
        raise ErrorExpresion("La expresión tiene un carácter nulo.")
    if "\n" in texto or "\r" in texto:
        raise ErrorExpresion("La expresión debe escribirse en una sola línea.")
    try:
        with warnings.catch_warnings():
            # ast.parse avisa de literales como "1if" o "\\d" y los acepta: el aviso es ruido
            # (el texto se rechaza después por lo que contiene), así que no se deja salir.
            warnings.simplefilter("ignore")
            arbol = ast.parse(texto, mode="eval")
    except SyntaxError as error:
        raise ErrorExpresion(_mensaje_de_sintaxis(texto, error)) from None
    except (ValueError, RecursionError, MemoryError):
        raise ErrorExpresion("La expresión es demasiado compleja o no se pudo interpretar.") from None
    return arbol.body, nombres


# ---------------------------------------------------------------------------
# Compilación a un árbol de funciones
# ---------------------------------------------------------------------------

def _rechazo_de_constante(valor: object) -> str:
    if valor is None or isinstance(valor, bool):
        return "No se admiten los valores True, False ni None: usa solo números."
    if isinstance(valor, (str, bytes)):
        return "No se admiten textos entre comillas: usa solo números."
    if isinstance(valor, complex):
        return "No se admiten números complejos (como 2j): usa solo números reales."
    return "No se admiten los puntos suspensivos (...): usa solo números."


def _constante(valor: object) -> Evaluador:
    if type(valor) not in (int, float):  # ni bool, ni complejos, ni textos
        raise ErrorExpresion(_rechazo_de_constante(valor))
    try:
        numero = float(valor)  # type: ignore[arg-type]
    except OverflowError:  # un entero de cientos de cifras
        numero = math.inf
    if not math.isfinite(numero):
        raise ErrorExpresion("Un número de la expresión es demasiado grande.")
    return lambda env: numero


def _nombre(nodo: ast.Name, nombres: frozenset[str]) -> Evaluador:
    nombre = nodo.id
    if nombre in nombres:
        return lambda env: float(env[nombre])
    if nombre in CONSTANTES_PERMITIDAS:
        valor = CONSTANTES_PERMITIDAS[nombre]
        return lambda env: valor
    if nombre in FUNCIONES_PERMITIDAS:
        raise ErrorExpresion(
            f"{_citar(nombre)} es una función: escríbela con paréntesis, por ejemplo {nombre}(x)."
        )
    raise ErrorExpresion(f"La variable {_citar(nombre)} no está declarada.")


def _operacion_binaria(nodo: ast.BinOp, nombres: frozenset[str], nivel: int) -> Evaluador:
    tipo = type(nodo.op)
    if tipo is ast.BitXor:
        raise ErrorExpresion(
            'El símbolo "^" no es una potencia: la potencia se escribe ** (por ejemplo x**2).'
        )
    if tipo not in _BINARIOS:
        raise ErrorExpresion(
            f'El operador "{_BINARIOS_RECHAZADOS.get(tipo, "?")}" no está permitido: '
            "usa + - * / // % **."
        )
    operar = _BINARIOS[tipo]
    izquierda = _compilar(nodo.left, nombres, nivel + 1)
    derecha = _compilar(nodo.right, nombres, nivel + 1)
    return lambda env: _finito(operar(izquierda(env), derecha(env)))


def _operacion_unaria(nodo: ast.UnaryOp, nombres: frozenset[str], nivel: int) -> Evaluador:
    tipo = type(nodo.op)
    if tipo not in (ast.USub, ast.UAdd):
        raise ErrorExpresion(
            f'El operador "{_UNARIOS_RECHAZADOS.get(tipo, "?")}" no está permitido: '
            "los signos son + y -."
        )
    operando = _compilar(nodo.operand, nombres, nivel + 1)
    if tipo is ast.UAdd:
        return operando
    return lambda env: -operando(env)


def _llamada(nodo: ast.Call, nombres: frozenset[str], nivel: int) -> Evaluador:
    if not isinstance(nodo.func, ast.Name):
        _compilar(nodo.func, nombres, nivel + 1)  # primero el motivo concreto (atributo, lambda...)
        raise ErrorExpresion("Solo se pueden llamar funciones escribiendo su nombre, como sin(x).")
    nombre = nodo.func.id
    if nombre not in FUNCIONES_PERMITIDAS:
        if nombre in nombres:
            raise ErrorExpresion(
                f"{_citar(nombre)} es una variable, no una función: no lleva paréntesis."
            )
        raise ErrorExpresion(
            f"La función {_citar(nombre)} no está permitida; las disponibles son: "
            f"{_LISTA_FUNCIONES}."
        )
    if nodo.keywords:
        raise ErrorExpresion("Las funciones solo aceptan argumentos posicionales, sin nombre=valor.")
    recibidos = len(nodo.args)
    if nombre in _FUNCIONES_VARIADAS:
        if recibidos < 2:
            raise ErrorExpresion(
                f"La función {nombre} necesita al menos 2 argumentos y recibió {_argumentos(recibidos)}."
            )
    elif recibidos != 1:
        raise ErrorExpresion(
            f"La función {nombre} necesita exactamente 1 argumento y recibió {_argumentos(recibidos)}."
        )
    funcion = FUNCIONES_PERMITIDAS[nombre]
    argumentos = [_compilar(argumento, nombres, nivel + 1) for argumento in nodo.args]
    if len(argumentos) == 1:
        unico = argumentos[0]
        return lambda env: _finito(funcion(unico(env)))
    return lambda env: _finito(funcion(*[argumento(env) for argumento in argumentos]))


def _compilar(nodo: ast.expr, nombres: frozenset[str], nivel: int) -> Evaluador:
    """Convierte un nodo en una función ``env -> float``; solo acepta la lista blanca.

    ``nivel`` es la profundidad del nodo (la raíz es 1): se comprueba antes de
    descender, así la recursión nunca pasa de ``MAX_PROFUNDIDAD`` llamadas.
    """
    if nivel > MAX_PROFUNDIDAD:
        raise ErrorExpresion(
            f"La expresión es demasiado profunda: no puede tener más de {MAX_PROFUNDIDAD} "
            f"niveles (signos o llamadas anidados) ni más de {MAX_PROFUNDIDAD} términos "
            "encadenados en una suma o un producto."
        )
    if isinstance(nodo, ast.Constant):
        return _constante(nodo.value)
    if isinstance(nodo, ast.Name):
        return _nombre(nodo, nombres)
    if isinstance(nodo, ast.BinOp):
        return _operacion_binaria(nodo, nombres, nivel)
    if isinstance(nodo, ast.UnaryOp):
        return _operacion_unaria(nodo, nombres, nivel)
    if isinstance(nodo, ast.Call):
        return _llamada(nodo, nombres, nivel)
    descripcion = _NO_ADMITIDOS.get(type(nodo), "esta construcción")
    raise ErrorExpresion(f"No se admite {descripcion}: usa solo números, variables, operadores y funciones.")


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def compilar_funcion(texto: str, variables: Sequence[str]) -> Evaluador:
    """Compila una expresión aritmética en una función ``{variable: valor} -> float``.

    ``variables`` son los nombres declarados. Lanza ``ErrorExpresion`` si el
    texto o un nombre no son válidos; la función devuelta sigue el contrato de
    evaluación del módulo (un ``float`` finito o ``OverflowError``,
    ``ZeroDivisionError`` o ``ValueError``).
    """
    cuerpo, nombres = _analizar(texto, variables)
    if isinstance(cuerpo, ast.Compare):
        raise ErrorExpresion(
            "La función no puede contener comparaciones (<=, >=, ==...): "
            "las comparaciones solo se escriben en las restricciones."
        )
    raiz = _compilar(cuerpo, nombres, 1)
    return lambda env: _finito(raiz(env))


def compilar_restriccion(texto: str, variables: Sequence[str]) -> Evaluador:
    """Compila una restricción ``a OP b`` en una función que devuelve su **violación**.

    Debe tener una sola comparación (``<=``, ``>=``, ``<``, ``>`` o ``==``; las
    comparaciones encadenadas y ``!=`` se rechazan). La violación es ``0.0`` si
    se cumple y, si no, qué tan lejos está:

    * ``a <= b`` y ``a < b``: ``max(0, a - b)``;
    * ``a >= b`` y ``a > b``: ``max(0, b - a)``;
    * ``a == b``: ``abs(a - b)``.

    ``<`` y ``>`` se comportan como ``<=`` y ``>=``: la penalización es continua
    y el borde (``x < 3`` con ``x = 3``) no se penaliza. Un ``==`` entre reales
    casi nunca se cumple exacto, pero su penalización guía igualmente la búsqueda.
    """
    cuerpo, nombres = _analizar(texto, variables)
    if not isinstance(cuerpo, ast.Compare):
        _compilar(cuerpo, nombres, 1)  # primero los errores concretos (nombres, and/or...)
        raise ErrorExpresion(
            "Falta el operador de comparación: escribe la restricción con <=, >=, <, > o == "
            "(por ejemplo x + y <= 4)."
        )
    if len(cuerpo.ops) != 1:
        raise ErrorExpresion(
            "No se pueden encadenar comparaciones (como 1 < x < 3): escribe una restricción "
            "por cada condición."
        )
    tipo = type(cuerpo.ops[0])
    if tipo in _COMPARACIONES_RECHAZADAS:
        raise ErrorExpresion(
            f'La comparación "{_COMPARACIONES_RECHAZADAS[tipo]}" no está permitida: '
            "usa <=, >=, <, > o ==."
        )
    izquierda = _compilar(cuerpo.left, nombres, 2)
    derecha = _compilar(cuerpo.comparators[0], nombres, 2)

    if tipo is ast.Eq:
        return lambda env: abs(_finito(izquierda(env) - derecha(env)))
    signo = 1.0 if tipo in (ast.LtE, ast.Lt) else -1.0
    return lambda env: max(0.0, signo * _finito(izquierda(env) - derecha(env)))
