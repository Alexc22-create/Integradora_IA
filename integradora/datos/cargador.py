"""Carga de archivos JSON: lectura segura, detección de formato y normalización.

El cargador convierte el texto de un archivo en un ``Problema*`` de
``modelos.py``. Nunca lanza excepciones: cualquier fallo se devuelve como un
``ResultadoCarga`` con al menos una incidencia de severidad ``error`` escrita
en español. Las reglas de validación del contenido (límites de tamaño, costos
negativos, bucles, conexidad, etc.) son responsabilidad de ``validador.py``,
que ``cargar_texto`` invoca antes y después de normalizar. Los helpers de
incidencias y de formato que comparten ambos módulos se definen en el
validador; aquí se importan (``detectar_formato`` y ``Formato`` se reexportan).
"""
import json
import math
from pathlib import Path, PurePath
from typing import Callable, Literal

from integradora.datos.modelos import (
    agregar_inversas,
    ProblemaPaisaje,
    contar_alcanzables as _contar_alcanzables,
    es_arbol as _es_arbol,
    estados_esperados,
    Heuristica,
    Incidencia,
    ParametrosGA,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ResultadoCarga,
    Variable,
)
from integradora.datos.validador import (
    MAX_BYTES,
    MAX_ESTADOS,
    Formato,  # noqa: F401  se reexporta con detectar_formato: su ruta de importación histórica
    crear_advertencia,
    crear_error,
    describir_tipo,
    detectar_formato,
    forma_grafo,
    listar,
    nombre_de_nodo,
    nunca_lanza,
    recortar,
    resumir,
    validar_crudo,
    validar_problema,
)

# Las notas del profe escriben ".jason", por eso se acepta además de ".json".
EXTENSIONES_ADMITIDAS = (".json", ".jason", ".txt")

# Carpeta ``ejemplos_json/`` junto al paquete, sin depender del directorio actual.
_CARPETA_EJEMPLOS = Path(__file__).resolve().parents[2] / "ejemplos_json"

# Tras este número de errores el resto se resume en una sola advertencia.
_MAX_ERRORES = 20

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

def _fallo(*incidencias: Incidencia) -> ResultadoCarga:
    """Resultado sin problema cargado."""
    return ResultadoCarga(problema=None, incidencias=list(incidencias))


def _fallo_inesperado(exc: Exception) -> ResultadoCarga:
    return _fallo(
        crear_error(
            "archivo",
            f"Ocurrió un error inesperado al leer el archivo ({type(exc).__name__}).",
            "Revisa que el contenido sea un JSON válido con alguno de los "
            f"formatos admitidos. Detalle técnico: {recortar(str(exc), 120)}",
        )
    )


# Garantiza que la función pública devuelva siempre un ``ResultadoCarga``.
_nunca_lanza = nunca_lanza(_fallo_inesperado)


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
    return crear_error(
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
        return None, crear_error(
            "archivo",
            "El JSON está anidado a demasiada profundidad para poder leerlo.",
            "Un grafo, un laberinto o una función no necesitan tantos niveles.",
        )
    except _ClaveDuplicada as exc:
        return None, crear_error(
            "archivo",
            f'La clave "{recortar(exc.args[0])}" aparece más de una vez en el mismo objeto.',
            "Cada nodo o campo debe escribirse una sola vez.",
        )
    except _ValorNoFinito as exc:
        return None, crear_error(
            "archivo",
            f"El archivo contiene el valor no finito {recortar(exc.args[0])}.",
            "JSON no admite NaN, Infinity ni números fuera del rango de un decimal; "
            "usa números finitos.",
        )
    except ValueError as exc:  # p. ej. un entero con miles de dígitos
        return None, crear_error(
            "archivo",
            "El archivo contiene un valor que no se puede leer "
            "(por ejemplo, un número con demasiados dígitos).",
            f"Usa números de tamaño razonable. Detalle técnico: {recortar(str(exc), 80)}",
        )
    return datos, None


# ---------------------------------------------------------------------------
# Formato no reconocido (la detección, ``detectar_formato``, vive en el validador)
# ---------------------------------------------------------------------------

def _incidencia_formato_desconocido(datos: object) -> Incidencia:
    if not isinstance(datos, dict):
        return crear_error(
            "raíz",
            "La raíz del archivo debe ser un objeto JSON ({ ... }), "
            f"pero es {describir_tipo(datos)}.",
            _SUGERENCIA_FORMATOS,
        )
    if not datos:
        return crear_error(
            "raíz",
            "El objeto raíz está vacío: no hay nodos, laberinto ni función.",
            _SUGERENCIA_FORMATOS,
        )
    return crear_error(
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
            self.incidencias.append(crear_error(ubicacion, mensaje, sugerencia))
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
        self.incidencias.append(crear_advertencia(ubicacion, mensaje, sugerencia))

    def nombre(self, valor: object) -> str | None:
        """Nombre de nodo (ver ``nombre_de_nodo``); anota los que eran números."""
        texto = nombre_de_nodo(valor)
        if texto is not None and not isinstance(valor, str):
            self.numericos[texto] = None
        return texto

    def cerrar(self) -> list[Incidencia]:
        """Añade las advertencias agregadas y devuelve todas las incidencias."""
        if self.numericos:
            self.advertencia(
                "raíz",
                "Se convirtieron a texto los nombres de nodo escritos como número: "
                f"{listar(list(self.numericos))}.",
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
                            f'El vecino {resumir(vecino)} del nodo "{origen}" no es un '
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
                            f"número finito (vale {resumir(costo)}).",
                            "Escribe el costo como un número, por ejemplo 2 o 3.5.",
                        )
                    )
                    continue
                destinos[vecino] = numero
        adyacencia[origen] = destinos

    # Una referencia a un nodo sin entrada propia es un error (manual §5).
    faltan: dict[str, None] = {}
    for destinos in adyacencia.values():
        for vecino in destinos:
            if vecino not in adyacencia:
                faltan[vecino] = None
    if faltan:
        nombres = list(faltan)
        lector.error(
            "raíz",
            f"Los nodos {listar(nombres)} aparecen como vecinos pero no existen como "
            "nodo del grafo (no tienen entrada propia).",
            f'Agrega una entrada para cada uno (por ejemplo "{nombres[0]}": []) o corrige '
            "el nombre del vecino.",
        )
    return adyacencia


def _es_dirigido(adyacencia: dict[str, dict[str, float]]) -> bool:
    """Alguna arista no tiene su inversa con el mismo costo."""
    return any(
        adyacencia[destino].get(origen) != costo
        for origen, destinos in adyacencia.items()
        for destino, costo in destinos.items()
    )


def _motivo_no_arbol(adyacencia: dict[str, dict[str, float]], dirigido: bool) -> str:
    """Por qué un grafo declarado como árbol no lo es (texto para el mensaje de error)."""
    if dirigido:
        padres: dict[str, list[str]] = {nodo: [] for nodo in adyacencia}
        for origen, destinos in adyacencia.items():
            for destino in destinos:
                if destino != origen:
                    padres[destino].append(origen)
        for nodo, lista in padres.items():
            if len(lista) > 1:
                return (
                    f'el nodo "{nodo}" tiene {len(lista)} padres ({listar(lista)}); '
                    "en un árbol cada nodo tiene un solo padre"
                )
        raices = [nodo for nodo, lista in padres.items() if not lista]
        if not raices:
            return "no tiene raíz: todos los nodos tienen padre, así que hay un ciclo"
        if len(raices) > 1:
            return (
                f"tiene {len(raices)} raíces ({listar(raices)}); un árbol dirigido "
                "tiene una sola raíz"
            )
        return f'hay nodos que no se alcanzan desde la raíz "{raices[0]}" (hay un ciclo aparte)'

    vecinos: dict[str, set[str]] = {nodo: set() for nodo in adyacencia}
    aristas: set[frozenset[str]] = set()
    for origen, destinos in adyacencia.items():
        for destino in destinos:
            if destino != origen:
                vecinos[origen].add(destino)
                vecinos[destino].add(origen)
                aristas.add(frozenset((origen, destino)))
    if adyacencia and _contar_alcanzables(next(iter(adyacencia)), vecinos) < len(adyacencia):
        return "no es conexo: hay nodos que no se pueden alcanzar desde los demás"
    return (
        f"tiene un ciclo: {len(adyacencia)} nodos y {len(aristas)} aristas "
        f"(un árbol tiene {len(adyacencia) - 1})"
    )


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


def _leer_heuristica(lector: _Lector, datos: dict, nodos: dict) -> Heuristica | None:
    """Lee ``heuristica`` en la forma del manual (``{nodo: h}`` + ``objetivo_heuristica``)
    o en la anidada (``{"objetivo", "valores"}``). Una heurística inválida se ignora
    con una advertencia: los demás algoritmos siguen disponibles."""
    crudo = datos.get("heuristica")
    if crudo is None:
        return None
    if not isinstance(crudo, dict) or not crudo:
        lector.advertencia(
            "heuristica",
            "La heurística debe ser un objeto {nodo: número} junto con "
            "'objetivo_heuristica' (el nodo al que apunta); se ignora.",
        )
        return None
    if isinstance(crudo.get("valores"), dict):  # forma anidada
        objetivo = lector.nombre(crudo.get("objetivo"))
        valores_crudos = crudo["valores"]
        base = "heuristica.valores"
        if objetivo is None or not valores_crudos:
            lector.advertencia(
                "heuristica",
                "La heurística debe tener 'objetivo' (un nodo) y 'valores' "
                "(un número por nodo); se ignora.",
            )
            return None
    else:  # forma del manual §4.4
        declarado = datos.get("objetivo_heuristica", datos.get("objetivo"))
        objetivo = lector.nombre(declarado) if declarado is not None else None
        valores_crudos = crudo
        base = "heuristica"
        if objetivo is None:
            lector.advertencia(
                "heuristica",
                "Falta 'objetivo_heuristica': no se sabe para qué objetivo valen los h(n); "
                "se ignora la heurística.",
                'Agrega por ejemplo "objetivo_heuristica": "C".',
            )
            return None
    if objetivo not in nodos:
        lector.advertencia(
            "objetivo_heuristica",
            f'El objetivo de la heurística, "{objetivo}", no es un nodo del grafo; '
            "se ignora la heurística.",
            "Escribe el nombre exacto de uno de los nodos del grafo.",
        )
        return None
    valores: dict[str, float] = {}
    for nodo, valor in valores_crudos.items():
        numero = _numero(valor)
        if numero is None:
            lector.advertencia(
                f"{base}.{nodo}",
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
            f"Se ignoraron las posiciones de {listar(invalidos)}: cada una debe ser "
            "[x, y] con dos números.",
        )
    return posiciones or None


def _avisar_costos_distintos(lector: _Lector, adyacencia: dict[str, dict[str, float]]) -> None:
    """Avisa de las aristas de un grafo "no dirigido" que cuestan distinto según el sentido."""
    distintas: list[str] = []
    for origen, destinos in adyacencia.items():
        for destino, costo in destinos.items():
            inverso = adyacencia.get(destino, {}).get(origen)
            if inverso is not None and inverso != costo and origen < destino:
                distintas.append(f'{origen}→{destino}: {costo:g} y {destino}→{origen}: {inverso:g}')
    if distintas:
        lector.advertencia(
            "dirigido",
            'El archivo declara "dirigido": false (no dirigido), pero estas aristas cuestan '
            f"distinto según el sentido ({'; '.join(distintas[:5])}"
            f"{'; …' if len(distintas) > 5 else ''}). Se conserva cada costo tal como está escrito.",
            'Si el costo debe ser el mismo en los dos sentidos, corrígelo; si no, declara "dirigido": true.',
        )


def _construir_grafo(
    lector: _Lector, crudo: dict, forma: str, extras: dict
) -> ProblemaGrafo | None:
    """Normaliza un grafo; ``extras`` es el objeto del formato extendido (o ``{}``)."""
    adyacencia = _normalizar_adyacencia(lector, crudo, forma)
    if lector.hay_errores:
        return None

    dirigido = _es_dirigido(adyacencia)
    declarada = False
    if "dirigido" in extras:
        if isinstance(extras["dirigido"], bool):
            dirigido = extras["dirigido"]  # el campo fuerza el valor calculado
            declarada = True
            if not dirigido:
                _avisar_costos_distintos(lector, adyacencia)
                # "no dirigido" se cumple: cada arista se recorre en los dos sentidos
                adyacencia = agregar_inversas(adyacencia)
        else:
            lector.advertencia(
                "dirigido",
                "El campo 'dirigido' debe ser true o false; se calcula a partir de las aristas.",
            )

    es_arbol = _es_arbol(adyacencia, dirigido)
    tipo_declarado = extras.get("tipo")
    if isinstance(tipo_declarado, str) and tipo_declarado.strip().lower() == "arbol" and not es_arbol:
        lector.error(
            "tipo",
            'El archivo declara "tipo": "arbol" pero el grafo no es un árbol: '
            f"{_motivo_no_arbol(adyacencia, dirigido)}.",
            'Corrige las aristas o declara "tipo": "grafo".',
        )
        return None

    return ProblemaGrafo(
        adyacencia=adyacencia,
        dirigido=dirigido,
        ponderado=forma == "grafo_costos",
        tipo="arbol" if es_arbol else "grafo",
        direccion_declarada=declarada,
        heuristica=_leer_heuristica(lector, extras, adyacencia),
        posiciones=_leer_posiciones(lector, extras.get("posiciones")),
        inicio=_leer_nodo_opcional(lector, extras, "inicio"),
        objetivo=_leer_nodo_opcional(lector, extras, "objetivo"),
    )


def _construir_grafo_extendido(lector: _Lector, datos: dict) -> ProblemaGrafo | None:
    crudo = datos["grafo"]
    forma = forma_grafo(crudo)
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
                    f"{resumir(celda)} y debe ser un número entero.",
                    "Usa 0 para una celda libre y 1 para una pared.",
                )
                return None
        matriz.append(list(fila))
    movimientos = _leer_movimientos(lector, datos)
    costo_movimiento = _leer_costo_de_movimiento(lector, datos, "costo_movimiento")
    costo_diagonal = _leer_costo_de_movimiento(lector, datos, "costo_diagonal")
    if lector.hay_errores:
        return None
    if costo_diagonal is not None and movimientos == 4:
        lector.advertencia(
            "costo_diagonal",
            "Con 4 movimientos no hay diagonales: el campo 'costo_diagonal' se ignora.",
        )
        costo_diagonal = None
    return ProblemaLaberinto(
        matriz=matriz,
        inicio=_leer_celda(lector, datos, "inicio"),
        objetivo=_leer_celda(lector, datos, "objetivo"),
        movimientos=movimientos,
        costo_movimiento=1.0 if costo_movimiento is None else costo_movimiento,
        costo_diagonal=costo_diagonal,
    )


def _leer_movimientos(lector: _Lector, datos: dict) -> Literal[4, 8]:
    """Los movimientos autorizados del laberinto (4 u 8); 4 si no se declaran."""
    if "movimientos" not in datos:
        return 4
    crudo = datos["movimientos"]
    entero = _entero(crudo)
    if entero not in (4, 8):
        lector.error(
            "movimientos",
            f"El campo 'movimientos' vale {resumir(crudo)} y debe ser 4 u 8.",
            "Usa 4 para arriba, abajo, izquierda y derecha, u 8 para añadir las diagonales.",
        )
        return 4
    return entero  # type: ignore[return-value]


def _leer_costo_de_movimiento(lector: _Lector, datos: dict, campo: str) -> float | None:
    """Costo de un movimiento (número finito ≥ 0); ``None`` si el campo no está."""
    if campo not in datos:
        return None
    crudo = datos[campo]
    numero = _numero(crudo)
    if numero is None or numero < 0:
        lector.error(
            campo,
            f"El campo '{campo}' vale {resumir(crudo)} y debe ser un número mayor o igual a 0.",
            "Escribe el costo de cada movimiento, por ejemplo 1.",
        )
        return None
    return numero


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
                f"El parámetro '{campo}' debe ser {esperado} (vale {resumir(valor)}).",
            )
            continue
        valores[campo] = leido
    if desconocidos:  # una sola advertencia, aunque el archivo traiga miles
        lector.advertencia(
            "parametros",
            f"Parámetros desconocidos (se ignoran): {listar(desconocidos)}.",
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


def _construir_paisaje(lector: _Lector, datos: dict) -> ProblemaPaisaje | None:
    """Paisaje discreto del manual §4.5: ``dominio`` + ``valores_objetivo`` (uno por estado)."""
    objetivo = "max"
    if "objetivo" in datos:
        crudo = datos["objetivo"]
        if isinstance(crudo, str) and crudo.strip().lower() in ("max", "min"):
            objetivo = crudo.strip().lower()
        else:
            lector.error(
                "objetivo",
                'El campo opcional \'objetivo\' debe ser "max" o "min".',
                'Quítalo (se maximiza por omisión) o escribe "max" o "min".',
            )

    limites: dict[str, float] = {}
    dominio = datos.get("dominio")
    if not isinstance(dominio, dict):
        lector.error(
            "dominio",
            "Falta el campo 'dominio' o no es un objeto con 'min', 'max' y 'paso'.",
            'Por ejemplo {"min": 0, "max": 10, "paso": 1}.',
        )
    else:
        for clave in ("min", "max", "paso"):
            numero = _numero(dominio.get(clave))
            if numero is None:
                lector.error(
                    f"dominio.{clave}",
                    f"Falta '{clave}' en el dominio o no es un número finito "
                    f"(vale {resumir(dominio.get(clave))}).",
                    'Por ejemplo {"min": 0, "max": 10, "paso": 1}.',
                )
            else:
                limites[clave] = numero
        if "paso" in limites and limites["paso"] <= 0:
            lector.error(
                "dominio.paso",
                f"El paso del dominio debe ser mayor que cero (vale {limites['paso']:g}).",
                "Escribe un paso positivo, por ejemplo 1.",
            )
        elif len(limites) == 3 and limites["min"] > limites["max"]:
            lector.error(
                "dominio",
                f"El mínimo del dominio ({limites['min']:g}) es mayor que el máximo "
                f"({limites['max']:g}).",
                "Intercambia 'min' y 'max'.",
            )

    valores: list[float] = []
    crudos = datos.get("valores_objetivo")
    if not isinstance(crudos, list) or not crudos:
        lector.error(
            "valores_objetivo",
            "Falta 'valores_objetivo' o no es una lista con al menos un número.",
            "Escribe un valor por estado del dominio, por ejemplo [1, 3, 7, 9].",
        )
    else:
        for posicion, crudo in enumerate(crudos):
            numero = _numero(crudo)
            if numero is None:
                lector.error_perezoso(
                    lambda posicion=posicion, crudo=crudo: (
                        f"valores_objetivo[{posicion}]",
                        f"El valor {resumir(crudo)} de la posición {posicion} no es un "
                        "número finito.",
                        "Cada valor objetivo debe ser un número.",
                    )
                )
            else:
                valores.append(numero)
        coherente = len(limites) == 3 and limites["paso"] > 0 and limites["min"] <= limites["max"]
        if coherente and not lector.hay_errores:
            esperados = estados_esperados(limites["min"], limites["max"], limites["paso"])
            if esperados > MAX_ESTADOS:
                lector.error(
                    "dominio",
                    f"El dominio tiene demasiados estados (el máximo es {MAX_ESTADOS:,}).",
                    "Aumenta el paso o reduce el rango.",
                )
            elif len(valores) != esperados:
                lector.error(
                    "valores_objetivo",
                    f"El dominio de {limites['min']:g} a {limites['max']:g} con paso "
                    f"{limites['paso']:g} tiene {esperados} estados, pero "
                    f"'valores_objetivo' trae {len(valores)} valores.",
                    "Escribe exactamente un valor por estado, o ajusta el dominio.",
                )

    parametros = (
        _leer_parametros(lector, datos["parametros"])
        if "parametros" in datos
        else ParametrosGA(poblacion=20, generaciones=40)
    )
    if lector.hay_errores:
        return None
    return ProblemaPaisaje(
        dominio_min=limites["min"],
        dominio_max=limites["max"],
        paso=limites["paso"],
        valores=valores,
        objetivo=objetivo,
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
    elif formato == "paisaje":
        problema = _construir_paisaje(lector, datos)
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
            crear_error(
                "archivo",
                "El archivo está vacío.",
                "Sube un archivo JSON con un grafo, un laberinto o una función.",
            )
        )
    datos, error = _leer_json(texto)
    if error is not None:
        return _fallo(error)

    # 1) Validar el JSON crudo, antes de normalizar: así lo que no tiene sentido
    #    (matriz irregular, grafo gigante...) nunca llega a construirse.
    previas = validar_crudo(datos)
    if any(incidencia.severidad == "error" for incidencia in previas):
        return _fallo(*previas)

    # 2) Normalizar y 3) validar el problema ya construido (esto último también
    #    quita los bucles del grafo; un error descarta el problema).
    resultado = _convertir(datos)
    incidencias = previas + resultado.incidencias
    problema = resultado.problema
    if problema is not None:
        incidencias += validar_problema(problema)
        if any(incidencia.severidad == "error" for incidencia in incidencias):
            problema = None
    return ResultadoCarga(problema=problema, incidencias=incidencias)


@_nunca_lanza
def cargar_archivo(nombre: str, contenido: bytes) -> ResultadoCarga:
    """Carga un problema desde un archivo subido (extensión, tamaño y UTF-8)."""
    extension = PurePath(nombre).suffix.lower()
    if extension not in EXTENSIONES_ADMITIDAS:
        detalle = (
            f'La extensión "{extension}"' if extension else "Un archivo sin extensión"
        )
        return _fallo(
            crear_error(
                "archivo",
                f"{detalle} no es compatible con este programa.",
                "Usa un archivo con extensión " + ", ".join(EXTENSIONES_ADMITIDAS) + ".",
            )
        )
    if len(contenido) > MAX_BYTES:
        return _fallo(
            crear_error(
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
            crear_error(
                "archivo",
                "El archivo no está codificado en UTF-8 "
                f"(byte no válido en la posición {exc.start}).",
                "Guarda el archivo con codificación UTF-8 desde tu editor.",
            )
        )
    return cargar_texto(texto)


def listar_ejemplos() -> list[str]:
    """Nombres de los archivos de la carpeta ``ejemplos_json/``, en orden alfabético."""
    try:
        return sorted(
            ruta.name for ruta in _CARPETA_EJEMPLOS.glob("*.json") if ruta.is_file()
        )
    except OSError:
        return []


@_nunca_lanza
def cargar_ejemplo(nombre: str) -> ResultadoCarga:
    """Carga uno de los archivos de ``ejemplos_json/`` (solo nombres de la lista)."""
    disponibles = listar_ejemplos()
    if nombre not in disponibles:
        return _fallo(
            crear_error(
                "ejemplo",
                f'No existe el ejemplo "{recortar(str(nombre))}".',
                "Ejemplos disponibles: " + (", ".join(disponibles) or "ninguno") + ".",
            )
        )
    try:
        contenido = (_CARPETA_EJEMPLOS / nombre).read_bytes()
    except OSError as exc:
        return _fallo(
            crear_error("ejemplo", f'No se pudo leer el ejemplo "{nombre}": {exc.strerror}.')
        )
    return cargar_archivo(nombre, contenido)
