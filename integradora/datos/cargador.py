"""Carga de archivos JSON: lectura segura, detección de formato y normalización.

El cargador convierte el texto de un archivo en un ``Problema*`` de
``modelos.py``. Nunca lanza excepciones: cualquier fallo se devuelve como un
``ResultadoCarga`` con al menos una incidencia de severidad ``error`` escrita
en español. Las reglas de validación del contenido (límites de tamaño, costos
negativos, bucles, conexidad, etc.) son responsabilidad del validador.
"""
import functools
import json
import math
from pathlib import Path, PurePath
from typing import Callable, Literal

from integradora.datos.modelos import (
    Heuristica,
    Incidencia,
    ParametrosGA,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ResultadoCarga,
    Variable,
)

# Tamaño máximo de un archivo cargado (el validador lo reutilizará).
MAX_BYTES = 5 * 1024 * 1024

# Las notas del profe escriben ".jason", por eso se acepta además de ".json".
EXTENSIONES_ADMITIDAS = (".json", ".jason", ".txt")

# Carpeta ``ejemplos/`` junto al paquete, sin depender del directorio actual.
_CARPETA_EJEMPLOS = Path(__file__).resolve().parents[2] / "ejemplos"

# Tras este número de errores el resto se resume en una sola advertencia.
_MAX_ERRORES = 20

Formato = Literal["grafo_lista", "grafo_costos", "laberinto", "optimizacion", "extendido"]

# Claves que puede traer un laberinto (solo o en formato extendido).
_CLAVES_LABERINTO = frozenset({"laberinto", "inicio", "objetivo", "tipo"})

_CAMPOS_ENTEROS_GA = ("poblacion", "generaciones", "elitismo", "semilla")
_CAMPOS_PROBABILIDAD_GA = ("prob_cruce", "prob_mutacion")

_SUGERENCIA_FORMATOS = (
    'Usa un objeto con listas de vecinos ({"A": ["B"]}), con costos '
    '({"A": {"B": 2}}), con la clave "laberinto" (matriz de 0 y 1), con '
    '"funcion_objetivo" (texto) o con la clave "grafo" (formato extendido).'
)

# Traducción de los mensajes de ``json.JSONDecodeError`` (se compara el inicio).
_TRADUCCIONES_JSON = (
    ("Expecting value", "se esperaba un valor"),
    (
        "Expecting property name enclosed in double quotes",
        "se esperaba un nombre entre comillas dobles",
    ),
    ("Expecting ':' delimiter", "se esperaban dos puntos (:)"),
    (
        "Expecting ',' delimiter",
        "se esperaba una coma (,) o el cierre de la lista o del objeto",
    ),
    ("Unterminated string", "hay un texto sin cerrar (falta una comilla)"),
    ("Extra data", "hay contenido sobrante después del JSON"),
    (
        "Invalid control character",
        "hay un carácter de control no permitido dentro de un texto",
    ),
    ("Invalid \\escape", "hay una secuencia de escape inválida"),
    ("Invalid \\u", "hay una secuencia \\u inválida"),
)


# ---------------------------------------------------------------------------
# Utilidades de incidencias
# ---------------------------------------------------------------------------

def _error(ubicacion: str, mensaje: str, sugerencia: str = "") -> Incidencia:
    return Incidencia("error", ubicacion, mensaje, sugerencia)


def _advertencia(ubicacion: str, mensaje: str, sugerencia: str = "") -> Incidencia:
    return Incidencia("advertencia", ubicacion, mensaje, sugerencia)


def _fallo(*incidencias: Incidencia) -> ResultadoCarga:
    """Resultado sin problema cargado."""
    return ResultadoCarga(problema=None, incidencias=list(incidencias))


def _nunca_lanza(funcion):
    """Garantiza que la función pública devuelva un ``ResultadoCarga``."""

    @functools.wraps(funcion)
    def envoltura(*args, **kwargs):
        try:
            return funcion(*args, **kwargs)
        except Exception as exc:  # red de seguridad: nunca un traceback al usuario
            return _fallo(
                _error(
                    "archivo",
                    f"Ocurrió un error inesperado al leer el archivo ({type(exc).__name__}).",
                    "Revisa que el contenido sea un JSON válido con alguno de los "
                    f"formatos admitidos. Detalle técnico: {_recortar(str(exc), 120)}",
                )
            )

    return envoltura


def _recortar(texto: str, largo: int = 40) -> str:
    """Acorta un texto largo para que quepa en un mensaje."""
    return texto if len(texto) <= largo else texto[: largo - 1] + "…"


def _resumir(valor: object, largo: int = 40) -> str:
    """Valor JSON escrito como en el archivo (``null``, ``true``, ``"2"``), acortado."""
    if isinstance(valor, (list, dict)):
        return _describir_tipo(valor)
    return _recortar(json.dumps(valor, ensure_ascii=False), largo)


def _listar(nombres: list[str], limite: int = 5) -> str:
    """Lista de nombres entre comillas, con ``…`` si hay más de ``limite``."""
    texto = ", ".join(f'"{_recortar(nombre, 30)}"' for nombre in nombres[:limite])
    return texto + (", …" if len(nombres) > limite else "")


def _describir_tipo(valor: object) -> str:
    if valor is None:
        return "null"
    if isinstance(valor, bool):
        return "un valor verdadero/falso"
    if isinstance(valor, (int, float)):
        return "un número"
    if isinstance(valor, str):
        return "un texto"
    if isinstance(valor, list):
        return "una lista"
    return "un objeto"


def _numero(valor: object) -> float | None:
    """Número finito como ``float``; ``None`` si no lo es (texto, bool, null...)."""
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    try:
        numero = float(valor)
    except OverflowError:  # entero demasiado grande para un float
        return None
    return numero if math.isfinite(numero) else None


def _entero(valor: object) -> int | None:
    """Entero (acepta un float sin parte decimal); ``None`` si no lo es."""
    if isinstance(valor, bool):
        return None
    if isinstance(valor, int):
        return valor
    if isinstance(valor, float) and math.isfinite(valor) and valor.is_integer():
        return int(valor)
    return None


# ---------------------------------------------------------------------------
# Lectura segura del JSON
# ---------------------------------------------------------------------------

class _EntradaInvalida(ValueError):
    """Valor que ``json`` aceptaría pero que este cargador rechaza."""


class _ClaveDuplicada(_EntradaInvalida):
    pass


class _ValorNoFinito(_EntradaInvalida):
    pass


def _sin_claves_duplicadas(pares: list[tuple[str, object]]) -> dict:
    objeto: dict = {}
    for clave, valor in pares:
        if clave in objeto:
            raise _ClaveDuplicada(clave)
        objeto[clave] = valor
    return objeto


def _rechazar_constante(nombre: str):
    """``NaN``, ``Infinity`` y ``-Infinity`` no son JSON estándar."""
    raise _ValorNoFinito(nombre)


def _leer_flotante(literal: str) -> float:
    valor = float(literal)
    if not math.isfinite(valor):  # por ejemplo, 1e999
        raise _ValorNoFinito(literal)
    return valor


def _incidencia_json_mal_formado(exc: json.JSONDecodeError) -> Incidencia:
    explicacion = next(
        (es for ingles, es in _TRADUCCIONES_JSON if exc.msg.startswith(ingles)),
        exc.msg,
    )
    return _error(
        f"línea {exc.lineno}, columna {exc.colno}",
        f"El archivo no es un JSON válido: {explicacion} "
        f"(línea {exc.lineno}, columna {exc.colno}).",
        "Revisa las comas, las comillas dobles y las llaves o corchetes sin "
        "cerrar cerca de esa posición.",
    )


def _leer_json(texto: str) -> tuple[object, Incidencia | None]:
    """Interpreta el texto como JSON. Devuelve ``(datos, None)`` o ``(None, error)``."""
    try:
        datos = json.loads(
            texto,
            object_pairs_hook=_sin_claves_duplicadas,
            parse_constant=_rechazar_constante,
            parse_float=_leer_flotante,
        )
    except json.JSONDecodeError as exc:
        return None, _incidencia_json_mal_formado(exc)
    except RecursionError:
        return None, _error(
            "archivo",
            "El JSON está anidado a demasiada profundidad para poder leerlo.",
            "Un grafo, un laberinto o una función no necesitan tantos niveles.",
        )
    except _ClaveDuplicada as exc:
        return None, _error(
            "archivo",
            f'La clave "{_recortar(exc.args[0])}" aparece más de una vez en el mismo objeto.',
            "Cada nodo o campo debe escribirse una sola vez.",
        )
    except _ValorNoFinito as exc:
        return None, _error(
            "archivo",
            f"El archivo contiene el valor no finito {_recortar(exc.args[0])}.",
            "JSON no admite NaN, Infinity ni números fuera del rango de un decimal; "
            "usa números finitos.",
        )
    except ValueError as exc:  # p. ej. un entero con miles de dígitos
        return None, _error(
            "archivo",
            "El archivo contiene un valor que no se puede leer "
            "(por ejemplo, un número con demasiados dígitos).",
            f"Usa números de tamaño razonable. Detalle técnico: {_recortar(str(exc), 80)}",
        )
    return datos, None


# ---------------------------------------------------------------------------
# Detección de formato
# ---------------------------------------------------------------------------

def _es_lista_de_vecinos(valor: object) -> bool:
    """Lista de nodos (no contiene listas ni objetos): ``["B", "C"]``."""
    return isinstance(valor, list) and not any(
        isinstance(elemento, (list, dict)) for elemento in valor
    )


def _es_objeto_de_costos(valor: object) -> bool:
    """Objeto nodo→costo (sus valores no son listas ni objetos): ``{"B": 2}``."""
    return isinstance(valor, dict) and not any(
        isinstance(elemento, (list, dict)) for elemento in valor.values()
    )


def _forma_grafo(datos: dict) -> Literal["grafo_lista", "grafo_costos"] | None:
    """Forma de un grafo: todos los valores son listas, o todos son objetos."""
    if not datos:
        return None
    valores = list(datos.values())
    if all(_es_lista_de_vecinos(valor) for valor in valores):
        return "grafo_lista"
    if all(_es_objeto_de_costos(valor) for valor in valores):
        return "grafo_costos"
    return None


def _parece_laberinto(datos: dict) -> bool:
    valor = datos.get("laberinto")
    if not isinstance(valor, list) or not all(isinstance(fila, list) for fila in valor):
        return False
    # ``[]`` es ambiguo (matriz vacía o nodo sin vecinos): solo es un laberinto
    # si el resto de claves también lo son.
    return bool(valor) or set(datos) <= _CLAVES_LABERINTO


def detectar_formato(datos: object) -> Formato | None:
    """Detecta el formato por la forma de los valores, no solo por las claves.

    Un nodo llamado ``"laberinto"`` o ``"grafo"`` no confunde al detector
    porque se examina el tipo de su valor. Devuelve ``None`` si no se reconoce.
    """
    if not isinstance(datos, dict) or not datos:
        return None
    if isinstance(datos.get("funcion_objetivo"), str):
        return "optimizacion"
    if _parece_laberinto(datos):
        return "laberinto"
    forma = _forma_grafo(datos)
    if forma is not None:
        return forma
    if isinstance(datos.get("grafo"), dict):
        return "extendido"
    return None


def _incidencia_formato_desconocido(datos: object) -> Incidencia:
    if not isinstance(datos, dict):
        return _error(
            "raíz",
            "La raíz del archivo debe ser un objeto JSON ({ ... }), "
            f"pero es {_describir_tipo(datos)}.",
            _SUGERENCIA_FORMATOS,
        )
    if not datos:
        return _error(
            "raíz",
            "El objeto raíz está vacío: no hay nodos, laberinto ni función.",
            _SUGERENCIA_FORMATOS,
        )
    return _error(
        "raíz",
        "No se reconoce el formato del archivo: los valores no son todos listas de "
        "vecinos ni todos objetos con costos, y no hay una clave 'laberinto', "
        "'funcion_objetivo' o 'grafo' con la forma esperada.",
        _SUGERENCIA_FORMATOS,
    )


# ---------------------------------------------------------------------------
# Normalización
# ---------------------------------------------------------------------------

class _Lector:
    """Acumula las incidencias y conversiones de una normalización."""

    def __init__(self) -> None:
        self.incidencias: list[Incidencia] = []
        self.numericos: dict[str, None] = {}  # nombres convertidos de número a texto
        self._errores = 0

    @property
    def hay_errores(self) -> bool:
        return self._errores > 0

    def error(self, ubicacion: str, mensaje: str, sugerencia: str = "") -> None:
        if self._errores < _MAX_ERRORES:
            self.incidencias.append(_error(ubicacion, mensaje, sugerencia))
        self._errores += 1

    def error_perezoso(self, construir: Callable[[], tuple[str, str, str]]) -> None:
        """Como ``error``, pero el texto solo se construye si aún se va a mostrar.

        Evita formatear millones de mensajes en un archivo hostil: pasado el tope
        de ``_MAX_ERRORES`` basta con contar el error.
        """
        if self._errores < _MAX_ERRORES:
            self.error(*construir())
        else:
            self._errores += 1

    def advertencia(self, ubicacion: str, mensaje: str, sugerencia: str = "") -> None:
        self.incidencias.append(_advertencia(ubicacion, mensaje, sugerencia))

    def nombre(self, valor: object) -> str | None:
        """Nombre de nodo como texto: el texto se conserva tal cual y un entero se convierte."""
        if isinstance(valor, str):
            return valor
        if isinstance(valor, int) and not isinstance(valor, bool):
            texto = str(valor)
            self.numericos[texto] = None
            return texto
        return None

    def cerrar(self) -> list[Incidencia]:
        """Añade las advertencias agregadas y devuelve todas las incidencias."""
        if self.numericos:
            self.advertencia(
                "raíz",
                "Se convirtieron a texto los nombres de nodo escritos como número: "
                f"{_listar(list(self.numericos))}.",
                "Los nombres de nodo son siempre texto; escríbelos entre comillas.",
            )
        if self._errores > _MAX_ERRORES:
            self.advertencia(
                "raíz",
                f"Hay {self._errores - _MAX_ERRORES} errores más que no se muestran.",
            )
        return self.incidencias


def _normalizar_adyacencia(
    lector: _Lector, crudo: dict, forma: str
) -> dict[str, dict[str, float]]:
    """Convierte listas o costos a ``{origen: {destino: costo}}`` (sin costos: 1.0)."""
    adyacencia: dict[str, dict[str, float]] = {}
    for origen, vecinos in crudo.items():
        destinos: dict[str, float] = {}
        if forma == "grafo_lista":
            for posicion, vecino in enumerate(vecinos):
                nombre = lector.nombre(vecino)
                if nombre is None:
                    lector.error_perezoso(
                        lambda: (
                            f"{origen}[{posicion}]",
                            f'El vecino {_resumir(vecino)} del nodo "{origen}" no es un '
                            "nombre de nodo válido.",
                            "Los vecinos deben ser texto (o un número entero).",
                        )
                    )
                    continue
                destinos[nombre] = 1.0
        else:
            for vecino, costo in vecinos.items():
                numero = _numero(costo)
                if numero is None:
                    lector.error_perezoso(
                        lambda: (
                            f"{origen} → {vecino}",
                            f'El costo de la arista "{origen}" → "{vecino}" no es un '
                            f"número finito (vale {_resumir(costo)}).",
                            "Escribe el costo como un número, por ejemplo 2 o 3.5.",
                        )
                    )
                    continue
                destinos[vecino] = numero
        adyacencia[origen] = destinos

    # Un vecino sin entrada propia se crea como nodo sin salidas.
    creados: list[str] = []
    for destinos in list(adyacencia.values()):
        for vecino in destinos:
            if vecino not in adyacencia:
                adyacencia[vecino] = {}
                creados.append(vecino)
    if creados:
        lector.advertencia(
            "raíz",
            f"Los nodos {_listar(creados)} aparecen como vecinos pero no tienen "
            "entrada propia; se crearon como nodos sin salidas.",
            "Añade una entrada para cada nodo (puede ser una lista vacía).",
        )
    return adyacencia


def _es_dirigido(adyacencia: dict[str, dict[str, float]]) -> bool:
    """Alguna arista no tiene su inversa con el mismo costo."""
    return any(
        adyacencia[destino].get(origen) != costo
        for origen, destinos in adyacencia.items()
        for destino, costo in destinos.items()
    )


def _contar_alcanzables(inicio: str, vecinos: dict) -> int:
    """Nodos alcanzables desde ``inicio`` (recorrido iterativo, sin recursión)."""
    vistos = {inicio}
    pila = [inicio]
    while pila:
        actual = pila.pop()
        for siguiente in vecinos[actual]:
            if siguiente not in vistos:
                vistos.add(siguiente)
                pila.append(siguiente)
    return len(vistos)


def _es_arbol(adyacencia: dict[str, dict[str, float]], dirigido: bool) -> bool:
    """Árbol: conexo con n-1 aristas, o dirigido con una sola raíz y un padre por nodo."""
    if dirigido:
        padres = dict.fromkeys(adyacencia, 0)
        for destinos in adyacencia.values():
            for destino in destinos:
                padres[destino] += 1
        raices = [nodo for nodo, cantidad in padres.items() if cantidad == 0]
        if len(raices) != 1 or any(cantidad > 1 for cantidad in padres.values()):
            return False
        return _contar_alcanzables(raices[0], adyacencia) == len(adyacencia)

    vecinos: dict[str, set[str]] = {nodo: set() for nodo in adyacencia}
    aristas: set[frozenset[str]] = set()
    for origen, destinos in adyacencia.items():
        for destino in destinos:
            vecinos[origen].add(destino)
            vecinos[destino].add(origen)
            aristas.add(frozenset((origen, destino)))
    if len(aristas) != len(adyacencia) - 1:
        return False
    return _contar_alcanzables(next(iter(adyacencia)), vecinos) == len(adyacencia)


def _leer_nodo_opcional(lector: _Lector, datos: dict, campo: str) -> str | None:
    if datos.get(campo) is None:
        return None
    nombre = lector.nombre(datos[campo])
    if nombre is None:
        lector.advertencia(
            campo,
            f"El campo '{campo}' debe ser el nombre de un nodo (texto); se ignora.",
        )
    return nombre


def _leer_heuristica(lector: _Lector, crudo: object) -> Heuristica | None:
    if crudo is None:
        return None
    invalida = (
        "La heurística debe ser un objeto con 'objetivo' (un nodo) y 'valores' "
        "(un número por nodo); se ignora."
    )
    if not isinstance(crudo, dict):
        lector.advertencia("heuristica", invalida)
        return None
    objetivo = lector.nombre(crudo.get("objetivo"))
    valores_crudos = crudo.get("valores")
    if objetivo is None or not isinstance(valores_crudos, dict) or not valores_crudos:
        lector.advertencia("heuristica", invalida)
        return None
    valores: dict[str, float] = {}
    for nodo, valor in valores_crudos.items():
        numero = _numero(valor)
        if numero is None:
            lector.advertencia(
                f"heuristica.valores.{nodo}",
                f'El valor heurístico del nodo "{nodo}" no es un número finito; '
                "se ignora toda la heurística.",
            )
            return None
        valores[nodo] = numero
    return Heuristica(objetivo, valores)


def _leer_posiciones(
    lector: _Lector, crudo: object
) -> dict[str, tuple[float, float]] | None:
    if crudo is None:
        return None
    if not isinstance(crudo, dict):
        lector.advertencia(
            "posiciones",
            "Las posiciones deben ser un objeto {nodo: [x, y]}; se ignoran.",
        )
        return None
    posiciones: dict[str, tuple[float, float]] = {}
    invalidos: list[str] = []
    for nodo, par in crudo.items():
        if isinstance(par, list) and len(par) == 2:
            x, y = _numero(par[0]), _numero(par[1])
            if x is not None and y is not None:
                posiciones[nodo] = (x, y)
                continue
        invalidos.append(nodo)
    if invalidos:
        lector.advertencia(
            "posiciones",
            f"Se ignoraron las posiciones de {_listar(invalidos)}: cada una debe ser "
            "[x, y] con dos números.",
        )
    return posiciones or None


def _construir_grafo(
    lector: _Lector, crudo: dict, forma: str, extras: dict
) -> ProblemaGrafo | None:
    """Normaliza un grafo; ``extras`` es el objeto del formato extendido (o ``{}``)."""
    adyacencia = _normalizar_adyacencia(lector, crudo, forma)
    if lector.hay_errores:
        return None

    dirigido = _es_dirigido(adyacencia)
    if "dirigido" in extras:
        if isinstance(extras["dirigido"], bool):
            dirigido = extras["dirigido"]  # el campo fuerza el valor calculado
        else:
            lector.advertencia(
                "dirigido",
                "El campo 'dirigido' debe ser true o false; se calcula a partir de las aristas.",
            )

    return ProblemaGrafo(
        adyacencia=adyacencia,
        dirigido=dirigido,
        ponderado=forma == "grafo_costos",
        tipo="arbol" if _es_arbol(adyacencia, dirigido) else "grafo",
        heuristica=_leer_heuristica(lector, extras.get("heuristica")),
        posiciones=_leer_posiciones(lector, extras.get("posiciones")),
        inicio=_leer_nodo_opcional(lector, extras, "inicio"),
        objetivo=_leer_nodo_opcional(lector, extras, "objetivo"),
    )


def _construir_grafo_extendido(lector: _Lector, datos: dict) -> ProblemaGrafo | None:
    crudo = datos["grafo"]
    forma = _forma_grafo(crudo)
    if forma is None:
        lector.error(
            "grafo",
            "El campo 'grafo' no tiene la forma esperada: debe ser un objeto cuyos "
            "valores sean todos listas de vecinos o todos objetos con costos.",
            'Por ejemplo {"A": ["B"], "B": []} o {"A": {"B": 2}, "B": {}}.',
        )
        return None
    return _construir_grafo(lector, crudo, forma, datos)


def _leer_celda(lector: _Lector, datos: dict, campo: str) -> tuple[int, int] | None:
    crudo = datos.get(campo)
    if crudo is None:
        return None
    if (
        isinstance(crudo, list)
        and len(crudo) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in crudo)
    ):
        return (crudo[0], crudo[1])
    lector.advertencia(
        campo,
        f"El campo '{campo}' debe ser [fila, columna] con dos enteros; se ignora.",
    )
    return None


def _construir_laberinto(lector: _Lector, datos: dict) -> ProblemaLaberinto | None:
    crudo = datos["laberinto"]
    if not crudo:
        lector.error(
            "laberinto",
            "La matriz del laberinto está vacía.",
            "Escribe al menos una fila, por ejemplo [[0, 1], [0, 0]].",
        )
        return None
    matriz: list[list[int]] = []
    for fila_indice, fila in enumerate(crudo):
        if not isinstance(fila, list) or not fila:
            lector.error(
                f"laberinto[{fila_indice}]",
                f"La fila {fila_indice} del laberinto no es una lista de celdas.",
                "Cada fila debe ser una lista de números, por ejemplo [0, 1, 0].",
            )
            return None
        for columna, celda in enumerate(fila):
            if isinstance(celda, bool) or not isinstance(celda, int):
                lector.error(
                    f"laberinto[{fila_indice}][{columna}]",
                    f"La celda (fila {fila_indice}, columna {columna}) vale "
                    f"{_resumir(celda)} y debe ser un número entero.",
                    "Usa 0 para una celda libre y 1 para una pared.",
                )
                return None
        matriz.append(list(fila))
    return ProblemaLaberinto(
        matriz=matriz,
        inicio=_leer_celda(lector, datos, "inicio"),
        objetivo=_leer_celda(lector, datos, "objetivo"),
    )


def _leer_variable(lector: _Lector, nombre: str, crudo: object) -> Variable | None:
    ubicacion = f"variables.{nombre}"
    tipo = "real"
    if isinstance(crudo, list) and len(crudo) == 2:  # atajo [min, max]
        minimo, maximo = _numero(crudo[0]), _numero(crudo[1])
    elif isinstance(crudo, dict):
        minimo, maximo = _numero(crudo.get("min")), _numero(crudo.get("max"))
        tipo = crudo.get("tipo", "real")
        if tipo not in ("real", "entero"):
            lector.error(
                f"{ubicacion}.tipo",
                f'El tipo de la variable "{nombre}" debe ser "real" o "entero".',
            )
            return None
    else:
        lector.error(
            ubicacion,
            f'La variable "{nombre}" debe escribirse como [min, max] o como '
            '{"min": ..., "max": ..., "tipo": "real"}.',
        )
        return None
    if minimo is None or maximo is None:
        lector.error(
            ubicacion,
            f'Los límites de la variable "{nombre}" deben ser números finitos.',
        )
        return None
    return Variable(minimo, maximo, tipo)


def _leer_parametros(lector: _Lector, crudo: object) -> ParametrosGA:
    if crudo is None:
        return ParametrosGA()
    if not isinstance(crudo, dict):
        lector.error(
            "parametros",
            "Los parámetros deben ser un objeto, por ejemplo {\"poblacion\": 60}.",
        )
        return ParametrosGA()
    valores: dict[str, int | float] = {}
    desconocidos: list[str] = []
    for campo, valor in crudo.items():
        if campo in _CAMPOS_ENTEROS_GA:
            leido, esperado = _entero(valor), "un número entero"
        elif campo in _CAMPOS_PROBABILIDAD_GA:
            leido, esperado = _numero(valor), "un número"
        else:
            desconocidos.append(campo)
            continue
        if leido is None:
            lector.error(
                f"parametros.{campo}",
                f"El parámetro '{campo}' debe ser {esperado} (vale {_resumir(valor)}).",
            )
            continue
        valores[campo] = leido
    if desconocidos:  # una sola advertencia, aunque el archivo traiga miles
        lector.advertencia(
            "parametros",
            f"Parámetros desconocidos (se ignoran): {_listar(desconocidos)}.",
            "Los parámetros válidos son: "
            + ", ".join(_CAMPOS_ENTEROS_GA + _CAMPOS_PROBABILIDAD_GA)
            + ".",
        )
    return ParametrosGA(**valores)


def _construir_optimizacion(
    lector: _Lector, datos: dict
) -> ProblemaOptimizacion | None:
    objetivo = datos.get("objetivo")
    if not isinstance(objetivo, str) or objetivo.strip().lower() not in ("max", "min"):
        lector.error(
            "objetivo",
            "Falta el campo 'objetivo' o no es válido: debe ser \"max\" o \"min\".",
            "Indica si la función se maximiza (\"max\") o se minimiza (\"min\").",
        )
        objetivo = None

    variables: dict[str, Variable] = {}
    crudas = datos.get("variables")
    if not isinstance(crudas, dict) or not crudas:
        lector.error(
            "variables",
            "Falta el campo 'variables' o está vacío: debe ser un objeto con "
            "una entrada por variable.",
            'Por ejemplo {"x": [-10, 10], "y": {"min": 0, "max": 5, "tipo": "entero"}}.',
        )
    else:
        for nombre, cruda in crudas.items():
            variable = _leer_variable(lector, nombre, cruda)
            if variable is not None:
                variables[nombre] = variable

    restricciones = datos.get("restricciones", [])
    if not isinstance(restricciones, list) or not all(
        isinstance(r, str) for r in restricciones
    ):
        lector.error(
            "restricciones",
            "Las restricciones deben ser una lista de textos.",
            'Por ejemplo ["x + y <= 4"].',
        )
        restricciones = []

    parametros = _leer_parametros(lector, datos.get("parametros"))
    if lector.hay_errores or objetivo is None:
        return None
    return ProblemaOptimizacion(
        objetivo=objetivo.strip().lower(),
        funcion=datos["funcion_objetivo"],
        variables=variables,
        restricciones=list(restricciones),
        parametros=parametros,
    )


def _convertir(datos: object) -> ResultadoCarga:
    """Detecta el formato de ``datos`` y los normaliza a un ``Problema*``."""
    formato = detectar_formato(datos)
    if formato is None:
        return _fallo(_incidencia_formato_desconocido(datos))

    lector = _Lector()
    if formato in ("grafo_lista", "grafo_costos"):
        problema = _construir_grafo(lector, datos, formato, {})
    elif formato == "extendido":
        problema = _construir_grafo_extendido(lector, datos)
    elif formato == "laberinto":
        problema = _construir_laberinto(lector, datos)
    else:
        problema = _construir_optimizacion(lector, datos)

    incidencias = lector.cerrar()
    if lector.hay_errores:
        problema = None
    return ResultadoCarga(problema=problema, incidencias=incidencias)


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

@_nunca_lanza
def cargar_texto(texto: str) -> ResultadoCarga:
    """Carga un problema desde el texto de un JSON. Nunca lanza excepciones."""
    if texto.startswith("﻿"):  # BOM inicial
        texto = texto[1:]
    if not texto.strip():
        return _fallo(
            _error(
                "archivo",
                "El archivo está vacío.",
                "Sube un archivo JSON con un grafo, un laberinto o una función.",
            )
        )
    datos, error = _leer_json(texto)
    if error is not None:
        return _fallo(error)
    return _convertir(datos)


@_nunca_lanza
def cargar_archivo(nombre: str, contenido: bytes) -> ResultadoCarga:
    """Carga un problema desde un archivo subido (extensión, tamaño y UTF-8)."""
    extension = PurePath(nombre).suffix.lower()
    if extension not in EXTENSIONES_ADMITIDAS:
        detalle = (
            f'La extensión "{extension}"' if extension else "Un archivo sin extensión"
        )
        return _fallo(
            _error(
                "archivo",
                f"{detalle} no es compatible con este programa.",
                "Usa un archivo con extensión " + ", ".join(EXTENSIONES_ADMITIDAS) + ".",
            )
        )
    if len(contenido) > MAX_BYTES:
        return _fallo(
            _error(
                "archivo",
                "El archivo supera el tamaño máximo permitido de "
                f"{MAX_BYTES // (1024 * 1024)} MB (tiene {len(contenido):,} bytes).",
                "Reduce el archivo o divídelo en partes más pequeñas.",
            )
        )
    try:
        texto = contenido.decode("utf-8-sig")  # acepta UTF-8 con o sin BOM
    except UnicodeDecodeError as exc:
        return _fallo(
            _error(
                "archivo",
                "El archivo no está codificado en UTF-8 "
                f"(byte no válido en la posición {exc.start}).",
                "Guarda el archivo con codificación UTF-8 desde tu editor.",
            )
        )
    return cargar_texto(texto)


def listar_ejemplos() -> list[str]:
    """Nombres de los archivos de la carpeta ``ejemplos/``, en orden alfabético."""
    try:
        return sorted(
            ruta.name for ruta in _CARPETA_EJEMPLOS.glob("*.json") if ruta.is_file()
        )
    except OSError:
        return []


@_nunca_lanza
def cargar_ejemplo(nombre: str) -> ResultadoCarga:
    """Carga uno de los archivos de ``ejemplos/`` (solo nombres de la lista)."""
    disponibles = listar_ejemplos()
    if nombre not in disponibles:
        return _fallo(
            _error(
                "ejemplo",
                f'No existe el ejemplo "{_recortar(str(nombre))}".',
                "Ejemplos disponibles: " + (", ".join(disponibles) or "ninguno") + ".",
            )
        )
    try:
        contenido = (_CARPETA_EJEMPLOS / nombre).read_bytes()
    except OSError as exc:
        return _fallo(
            _error("ejemplo", f'No se pudo leer el ejemplo "{nombre}": {exc.strerror}.')
        )
    return cargar_archivo(nombre, contenido)
