"""Validación de entradas: reglas sobre el JSON crudo, el problema y la selección.

Hay tres momentos, cada uno con su función:

* ``validar_crudo``: sobre el JSON recién leído, *antes* de normalizarlo, para
  detectar lo que la normalización borraría o que no tendría sentido construir
  (valores mezclados, vecinos repetidos, matrices irregulares, grafos que
  superan los límites).
* ``validar_problema``: sobre el ``Problema`` ya normalizado (bucles, costos
  negativos, conexidad, límites; en una optimización, sus expresiones,
  variables y parámetros).
* ``validar_seleccion``: sobre el inicio y el objetivo que elige el usuario.

Ninguna función lanza excepciones: cada problema es una ``Incidencia`` de
severidad ``error`` (bloquea) o ``advertencia`` (informa), con un mensaje en
español que nombra el nodo, la celda o el campo. Este módulo solo depende de
``modelos`` para que el cargador pueda importarlo sin ciclos.
"""
import functools
import json
import math
from collections import Counter
from itertools import chain
from typing import Callable, Literal, TypeVar

from integradora.datos.modelos import (
    Incidencia,
    ParametrosGA,
    Problema,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ProblemaPaisaje,
    Variable,
    estados_esperados,
)
from integradora.optimizacion.expresiones import (
    CONSTANTES_PERMITIDAS,
    FUNCIONES_PERMITIDAS,
    ErrorExpresion,
    compilar_funcion,
    compilar_restriccion,
    validar_nombre_variable,
)

# Tamaño máximo de un archivo cargado, en bytes (lo comprueba el cargador).
MAX_BYTES = 5 * 1024 * 1024
# Un grafo con más nodos o aristas es un error y ni siquiera se normaliza.
MAX_NODOS = 2000
MAX_ARISTAS = 20_000
# Topes de una optimización: con más variables solo se avisa; con más
# restricciones o más evaluaciones (población × generaciones) es un error.
MAX_VARIABLES = 10
MAX_RESTRICCIONES = 100
MAX_EVALUACIONES = 1_000_000
MAX_ESTADOS = 100_000  # estados de un paisaje discreto

# Claves que puede traer un laberinto (solo o en formato extendido).
_CLAVES_LABERINTO = frozenset(
    {
        "laberinto", "inicio", "objetivo", "tipo",
        "movimientos", "costo_movimiento", "costo_diagonal",
    }
)

# Cuántos ejemplos concretos se citan en un mensaje agrupado.
_MAX_EJEMPLOS = 5

T = TypeVar("T")

_SUGERENCIA_GRAFO_PEQUENO = "Reduce el grafo o divídelo en partes más pequeñas."


# ---------------------------------------------------------------------------
# Utilidades compartidas con el cargador (públicas: el cargador las importa)
# ---------------------------------------------------------------------------

def _texto_seguro(texto: str) -> str:
    """Escapa lo que no se puede codificar como UTF-8 (sustitutos sueltos como ``\\ud800``).

    Un texto así haría fallar la pantalla al mostrarlo, por eso todas las
    incidencias pasan por aquí al crearse.
    """
    return texto.encode("utf-8", "backslashreplace").decode("utf-8")


def crear_error(ubicacion: str, mensaje: str, sugerencia: str = "") -> Incidencia:
    """Incidencia de severidad ``error`` (bloquea) con textos siempre mostrables."""
    return Incidencia(
        "error",
        _texto_seguro(ubicacion),
        _texto_seguro(mensaje),
        _texto_seguro(sugerencia),
    )


def crear_advertencia(ubicacion: str, mensaje: str, sugerencia: str = "") -> Incidencia:
    """Incidencia de severidad ``advertencia`` (informa) con textos siempre mostrables."""
    return Incidencia(
        "advertencia",
        _texto_seguro(ubicacion),
        _texto_seguro(mensaje),
        _texto_seguro(sugerencia),
    )


def nunca_lanza(al_fallar: Callable[[Exception], T]):
    """Decorador: si la función lanza, devuelve ``al_fallar(excepción)`` en su lugar.

    Cada módulo decide qué devolver (una lista de incidencias, un
    ``ResultadoCarga``...); el ``try/except`` es este y no se repite.
    """

    def decorador(funcion: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(funcion)
        def envoltura(*args, **kwargs):
            try:
                return funcion(*args, **kwargs)
            except Exception as exc:  # red de seguridad: nunca un traceback al usuario
                return al_fallar(exc)

        return envoltura

    return decorador


def recortar(texto: str, largo: int = 40) -> str:
    """Acorta un texto largo para que quepa en un mensaje."""
    return texto if len(texto) <= largo else texto[: largo - 1] + "…"


def listar(nombres: list[str], limite: int = _MAX_EJEMPLOS) -> str:
    """Lista de nombres entre comillas, con ``…`` si hay más de ``limite``."""
    texto = ", ".join(f'"{recortar(nombre, 30)}"' for nombre in nombres[:limite])
    return texto + (", …" if len(nombres) > limite else "")


def describir_tipo(valor: object) -> str:
    """Tipo de un valor JSON en palabras (``una lista``, ``un número``...)."""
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


def resumir(valor: object, largo: int = 40) -> str:
    """Valor JSON escrito como en el archivo (``null``, ``true``, ``"2"``), acortado."""
    if isinstance(valor, (list, dict)):
        return describir_tipo(valor)
    try:
        texto = json.dumps(valor, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):  # no es JSON o es un entero gigante
        texto = f"un valor de tipo {type(valor).__name__}"
    return recortar(texto, largo)


def nombre_de_nodo(valor: object) -> str | None:
    """Nombre de nodo como texto: el texto se conserva tal cual y un entero se convierte.

    Cualquier otro valor (``null``, booleano, decimal, lista...) no es un nombre
    y devuelve ``None``. Es la única definición: la usan el cargador al
    normalizar y el validador al contar nodos y detectar vecinos duplicados.
    """
    if isinstance(valor, str):
        return valor
    if isinstance(valor, int) and not isinstance(valor, bool):
        return str(valor)
    return None


def _sin_excepciones_validador(exc: Exception) -> list[Incidencia]:
    return [
        crear_error(
            "validación",
            "Ocurrió un error inesperado al validar la entrada "
            f"({type(exc).__name__}).",
            "Revisa que el contenido tenga alguno de los formatos admitidos.",
        )
    ]


# Los tres validadores devuelven siempre una lista de incidencias.
_sin_excepciones = nunca_lanza(_sin_excepciones_validador)


# Utilidades de este módulo.

def _nombre(nombre: str) -> str:
    """Nombre de nodo entre comillas y acortado."""
    return f'"{recortar(nombre, 30)}"'


def _valor(valor: object) -> str:
    """Valor para un mensaje de validación (más corto que el de ``resumir``)."""
    return resumir(valor, 30)


def _ubicacion(prefijo: str, nombre: str) -> str:
    return f"{prefijo}.{nombre}" if prefijo else nombre


def _plural(cantidad: int, singular: str, plural: str) -> str:
    return f"{cantidad:,} {singular if cantidad == 1 else plural}"


# ---------------------------------------------------------------------------
# Forma del JSON (la comparten este módulo y el cargador)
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


def forma_grafo(datos: dict) -> Literal["grafo_lista", "grafo_costos"] | None:
    """Forma de un grafo: todos los valores son listas, o todos son objetos."""
    if not datos:
        return None
    valores = list(datos.values())
    if all(_es_lista_de_vecinos(valor) for valor in valores):
        return "grafo_lista"
    if all(_es_objeto_de_costos(valor) for valor in valores):
        return "grafo_costos"
    return None


Formato = Literal[
    "grafo_lista", "grafo_costos", "laberinto", "optimizacion", "paisaje", "extendido"
]


def _parece_laberinto(datos: dict) -> bool:
    """La clave ``laberinto`` trae una lista de listas (y no es un nodo de un grafo)."""
    valor = datos.get("laberinto")
    if not isinstance(valor, list) or not all(isinstance(fila, list) for fila in valor):
        return False
    # ``[]`` es ambiguo (matriz vacía o nodo sin vecinos): solo es un laberinto
    # si el resto de claves también lo son.
    return bool(valor) or set(datos) <= _CLAVES_LABERINTO


def _parece_paisaje(datos: dict) -> bool:
    """Paisaje discreto del manual §4.5: lo marca ``problema`` o lo delata su forma."""
    if datos.get("problema") == "paisaje_discreto":
        return True
    if isinstance(datos.get("dominio"), dict) and isinstance(datos.get("valores_objetivo"), list):
        return True
    return datos.get("tipo") == "optimizacion" and "valores_objetivo" in datos


def detectar_formato(datos: object) -> Formato | None:
    """Detecta el formato por la forma de los valores, no solo por las claves.

    Un nodo llamado ``"laberinto"`` o ``"grafo"`` no confunde al detector
    porque se examina el tipo de su valor. Devuelve ``None`` si no se reconoce.
    """
    if not isinstance(datos, dict) or not datos:
        return None
    if isinstance(datos.get("funcion_objetivo"), str):
        return "optimizacion"
    if _parece_paisaje(datos):
        return "paisaje"
    if _parece_laberinto(datos):
        return "laberinto"
    forma = forma_grafo(datos)
    if forma is not None:
        return forma
    if isinstance(datos.get("grafo"), dict):
        return "extendido"
    return None


# ---------------------------------------------------------------------------
# Límites de tamaño (los usan el JSON crudo y el problema normalizado)
# ---------------------------------------------------------------------------

def _errores_de_limites(nodos: int, aristas: int, ubicacion: str) -> list[Incidencia]:
    """Errores por superar ``MAX_NODOS`` o ``MAX_ARISTAS``.

    Una arista es una entrada origen → destino de la lista de adyacencia.
    """
    errores = []
    if nodos > MAX_NODOS:
        errores.append(
            crear_error(
                ubicacion,
                f"El grafo tiene {nodos:,} nodos y el máximo permitido es {MAX_NODOS:,}.",
                _SUGERENCIA_GRAFO_PEQUENO,
            )
        )
    if aristas > MAX_ARISTAS:
        errores.append(
            crear_error(
                ubicacion,
                f"El grafo tiene {aristas:,} aristas y el máximo permitido es "
                f"{MAX_ARISTAS:,} (un grafo no dirigido escrito en ambos sentidos "
                "cuenta cada arista dos veces).",
                _SUGERENCIA_GRAFO_PEQUENO,
            )
        )
    return errores


# ---------------------------------------------------------------------------
# validar_crudo
# ---------------------------------------------------------------------------

def _forma_de_nodo(valor: object) -> Literal["lista", "costos"] | None:
    if _es_lista_de_vecinos(valor):
        return "lista"
    if _es_objeto_de_costos(valor):
        return "costos"
    return None


_DESCRIPCION_FORMA = {"lista": "una lista de vecinos", "costos": "un objeto con costos"}


def _validar_formato_mixto(grafo: dict, prefijo: str) -> list[Incidencia]:
    """Nodos que usan una lista junto a nodos que usan un objeto de costos.

    Solo se diagnostica el caso claro (todos los valores son lista u objeto de
    costos y hay de los dos); cualquier otro valor raro lo explica el cargador.
    """
    formas: dict[str, Literal["lista", "costos"]] = {}
    for nombre, valor in grafo.items():
        forma = _forma_de_nodo(valor)
        if forma is None:
            return []
        formas[nombre] = forma
    referencia, forma_referencia = next(iter(formas.items()))
    fuera = [nombre for nombre, forma in formas.items() if forma != forma_referencia]
    if not fuera:  # no ocurre: sin mezcla el cargador reconoce el grafo
        return []
    otra = "costos" if forma_referencia == "lista" else "lista"
    if len(fuera) == 1:
        sujeto, verbo = f"el nodo {_nombre(fuera[0])}", "usa"
    else:
        sujeto, verbo = f"los nodos {listar(fuera)}", "usan"
    return [
        crear_error(
            _ubicacion(prefijo, fuera[0]),
            f"El formato del grafo está mezclado: el nodo {_nombre(referencia)} usa "
            f"{_DESCRIPCION_FORMA[forma_referencia]}, pero {sujeto} {verbo} "
            f"{_DESCRIPCION_FORMA[otra]}.",
            "Usa el mismo formato en todos los nodos: listas de vecinos "
            '({"A": ["B"]}) o costos ({"A": {"B": 2}}).',
        )
    ]


def _nombres_de_nodos(grafo: dict) -> dict[str, None]:
    """Nodos del grafo (claves y vecinos) con los nombres normalizados, en orden de aparición."""
    nombres = dict.fromkeys(grafo)
    for vecinos in grafo.values():
        for vecino in vecinos:
            nombre = nombre_de_nodo(vecino)
            if nombre is not None:
                nombres[nombre] = None
    return nombres


def _nombres_no_codificables(nombres: dict[str, None]) -> list[str]:
    """Nombres con caracteres que no se pueden guardar como UTF-8 (``"\\ud800"``)."""
    try:
        "".join(nombres).encode("utf-8")  # una sola prueba para todos los nombres
        return []
    except UnicodeEncodeError:
        invalidos = []
        for nombre in nombres:
            try:
                nombre.encode("utf-8")
            except UnicodeEncodeError:
                invalidos.append(nombre)
        return invalidos


def _vecinos_duplicados(grafo: dict) -> list[tuple[str, str, int]]:
    """``(origen, vecino, veces)`` de cada vecino repetido en una lista, ya normalizados."""
    repetidos = []
    for origen, vecinos in grafo.items():
        if len(vecinos) < 2:
            continue
        nombres = (nombre_de_nodo(vecino) for vecino in vecinos)
        cuentas = Counter(nombre for nombre in nombres if nombre is not None)
        repetidos.extend(
            (origen, vecino, veces) for vecino, veces in cuentas.items() if veces > 1
        )
    return repetidos


def _advertencia_duplicados(
    repetidos: list[tuple[str, str, int]], prefijo: str
) -> Incidencia:
    origen, vecino, veces = repetidos[0]
    if len(repetidos) == 1:
        mensaje = (
            f"El nodo {_nombre(origen)} tiene el vecino duplicado {_nombre(vecino)} "
            f"({veces} veces); la arista se cuenta una sola vez."
        )
    else:
        ejemplos = ", ".join(
            f"{_nombre(o)} → {_nombre(v)}" for o, v, _ in repetidos[:_MAX_EJEMPLOS]
        )
        mensaje = (
            f"Hay {len(repetidos):,} vecinos duplicados en las listas de los nodos "
            f"(por ejemplo {ejemplos}{', …' if len(repetidos) > _MAX_EJEMPLOS else ''}); "
            "cada arista se cuenta una sola vez."
        )
    return crear_advertencia(
        _ubicacion(prefijo, origen),
        mensaje,
        "Escribe cada vecino una sola vez en la lista de su nodo.",
    )


def _validar_grafo_crudo(grafo: dict, prefijo: str) -> list[Incidencia]:
    """Reglas de un grafo recién leído (la raíz del archivo o su campo ``grafo``)."""
    ubicacion = prefijo or "raíz"
    if not grafo:
        return [
            crear_error(
                ubicacion,
                f"El campo '{prefijo}' está vacío: no tiene ningún nodo."
                if prefijo
                else "El objeto raíz está vacío: no hay nodos, laberinto ni función.",
                'Por ejemplo {"A": ["B"], "B": []} o {"A": {"B": 2}, "B": {}}.',
            )
        ]
    forma = forma_grafo(grafo)
    if forma is None:
        return _validar_formato_mixto(grafo, prefijo)

    # Los límites se comprueban primero y con contadores baratos: un grafo
    # enorme se rechaza sin recorrerlo ni normalizarlo.
    aristas = sum(len(vecinos) for vecinos in grafo.values())
    errores = _errores_de_limites(len(grafo), aristas, ubicacion)
    if errores:
        return errores
    nombres = _nombres_de_nodos(grafo)  # incluye los vecinos sin entrada propia
    errores = _errores_de_limites(len(nombres), aristas, ubicacion)
    if errores:
        return errores

    invalidos = _nombres_no_codificables(nombres)
    if invalidos:
        return [
            crear_error(
                _ubicacion(prefijo, invalidos[0]),
                f"El nombre de nodo {_nombre(invalidos[0])} contiene un carácter que "
                "no se puede guardar como texto (UTF-8)"
                + (f"; hay {len(invalidos)} nombres así." if len(invalidos) > 1 else "."),
                "Escribe los nombres de nodo con caracteres normales.",
            )
        ]

    # Los costos no numéricos, booleanos o no finitos los informa el cargador
    # al normalizar: aquí solo se revisa lo que la normalización borraría.
    if forma == "grafo_lista":
        repetidos = _vecinos_duplicados(grafo)
        if repetidos:
            return [_advertencia_duplicados(repetidos, prefijo)]
    return []


def _avisar_filas_irregulares(matriz: list[list]) -> Incidencia | None:
    """Filas vacías o de distinta longitud (con recuentos en C: la matriz puede ser enorme)."""
    largos = list(map(len, matriz))
    if 0 in largos:
        primera, cuantas = largos.index(0), largos.count(0)
        extra = f" (y {cuantas - 1} filas vacías más)" if cuantas > 1 else ""
        return crear_error(
            f"laberinto[{primera}]",
            f"La fila {primera} del laberinto está vacía{extra}.",
            "Cada fila debe ser una lista de números, por ejemplo [0, 1, 0].",
        )
    esperado = largos[0]
    if len(set(largos)) == 1:
        return None
    primera = next(i for i, largo in enumerate(largos) if largo != esperado)
    cuantas = len(largos) - largos.count(esperado)
    extra = f" (y {cuantas - 1} filas más)" if cuantas > 1 else ""
    return crear_error(
        f"laberinto[{primera}]",
        "Las filas del laberinto no tienen todas la misma longitud: la fila 0 tiene "
        f"{_plural(esperado, 'celda', 'celdas')}, pero la fila {primera} tiene "
        f"{_plural(largos[primera], 'celda', 'celdas')}{extra}.",
        "Todas las filas deben tener el mismo número de celdas.",
    )


def _celdas_invalidas(matriz: list[list]) -> tuple[int, list[tuple[int, int, object]]]:
    """Cuántas celdas no son el entero 0 ni el 1, y las primeras como ejemplo."""
    # Camino rápido, todo en C, para una matriz válida (``bool`` y ``float`` tienen
    # otro tipo que ``int``). ``set`` solo se aplica a los valores si son enteros.
    if set(map(type, chain.from_iterable(matriz))) <= {int} and set(
        chain.from_iterable(matriz)
    ) <= {0, 1}:
        return 0, []
    total = 0
    ejemplos: list[tuple[int, int, object]] = []
    for fila_indice, fila in enumerate(matriz):
        if set(map(type, fila)) <= {int} and set(fila) <= {0, 1}:
            continue
        for columna, celda in enumerate(fila):
            if type(celda) is int and celda in (0, 1):
                continue
            total += 1
            if len(ejemplos) < _MAX_EJEMPLOS:
                ejemplos.append((fila_indice, columna, celda))
    return total, ejemplos


def _validar_laberinto_crudo(matriz: list[list]) -> list[Incidencia]:
    """Matriz vacía, filas vacías o de distinta longitud y celdas distintas de 0 y 1."""
    if not matriz:
        return [
            crear_error(
                "laberinto",
                "La matriz del laberinto está vacía.",
                "Escribe al menos una fila, por ejemplo [[0, 1], [0, 0]].",
            )
        ]
    errores = []
    irregular = _avisar_filas_irregulares(matriz)
    if irregular is not None:
        errores.append(irregular)
    total, ejemplos = _celdas_invalidas(matriz)
    if total:
        fila, columna, celda = ejemplos[0]
        if total == 1:
            mensaje = (
                f"La celda (fila {fila}, columna {columna}) vale {_valor(celda)} y debe "
                "ser 0 (libre) o 1 (pared)."
            )
        else:
            citadas = ", ".join(
                f"(fila {f}, columna {c}) = {_valor(v)}" for f, c, v in ejemplos
            )
            mensaje = (
                f"Hay {total:,} celdas con un valor que no es 0 ni 1; por ejemplo "
                f"{citadas}{', …' if total > len(ejemplos) else ''}."
            )
        errores.append(
            crear_error(
                f"laberinto[{fila}][{columna}]",
                mensaje,
                "Usa 0 para una celda libre y 1 para una pared.",
            )
        )
    return errores


@_sin_excepciones
def validar_crudo(datos: object) -> list[Incidencia]:
    """Valida el JSON recién leído, antes de normalizarlo.

    Detecta valores mezclados (unos nodos con lista y otros con costos), el
    objeto vacío, los grafos que superan ``MAX_NODOS`` o ``MAX_ARISTAS``, los
    nombres de nodo que no se pueden guardar como UTF-8, los vecinos duplicados
    (la normalización los fundiría en silencio) y los laberintos con matriz
    vacía, irregular o con celdas distintas de 0 y 1. Una raíz que no es un
    objeto, un formato irreconocible, los costos inválidos y los problemas de
    optimización los informa el cargador al normalizar.
    """
    if not isinstance(datos, dict):
        return []
    if not datos:
        return _validar_grafo_crudo(datos, "")
    formato = detectar_formato(datos)  # el mismo despacho que usa el cargador
    if formato in ("optimizacion", "paisaje"):
        return []
    if formato == "laberinto":
        return _validar_laberinto_crudo(datos["laberinto"])
    if formato == "extendido":
        return _validar_grafo_crudo(datos["grafo"], "grafo")
    if formato is None:
        return _validar_formato_mixto(datos, "")
    return _validar_grafo_crudo(datos, "")


# ---------------------------------------------------------------------------
# validar_problema
# ---------------------------------------------------------------------------

def _quitar_bucles(problema: ProblemaGrafo) -> list[Incidencia]:
    """Elimina las aristas de un nodo hacia sí mismo y avisa."""
    con_bucle = [nodo for nodo, destinos in problema.adyacencia.items() if nodo in destinos]
    if not con_bucle:
        return []
    for nodo in con_bucle:
        del problema.adyacencia[nodo][nodo]
    if len(con_bucle) == 1:
        mensaje = (
            f"El nodo {_nombre(con_bucle[0])} tiene una arista hacia sí mismo (bucle); "
            "se elimina porque no aporta a la búsqueda."
        )
    else:
        mensaje = (
            f"Hay {len(con_bucle):,} nodos con aristas hacia sí mismos (bucles), por "
            f"ejemplo {listar(con_bucle)}; se eliminan porque no aportan a la búsqueda."
        )
    return [crear_advertencia(con_bucle[0], mensaje, "Quita las aristas de un nodo hacia sí mismo.")]


def _avisar_costos_negativos(problema: ProblemaGrafo) -> list[Incidencia]:
    negativas = [
        (origen, destino, costo)
        for origen, destinos in problema.adyacencia.items()
        for destino, costo in destinos.items()
        if costo < 0
    ]
    if not negativas:
        return []
    origen, destino, costo = negativas[0]
    if len(negativas) == 1:
        mensaje = (
            f"La arista {_nombre(origen)} → {_nombre(destino)} tiene un costo negativo "
            f"({costo:g})."
        )
    else:
        ejemplos = ", ".join(
            f"{_nombre(o)} → {_nombre(d)} ({c:g})" for o, d, c in negativas[:3]
        )
        mensaje = (
            f"Hay {len(negativas):,} aristas con costo negativo (por ejemplo {ejemplos}"
            f"{', …' if len(negativas) > 3 else ''})."
        )
    return [
        crear_advertencia(
            f"{origen} → {destino}",
            mensaje,
            "Con costos negativos se excluyen UCS, Greedy y A*; BFS y DFS siguen "
            "disponibles.",
        )
    ]


def _grupos_conectados(adyacencia: dict[str, dict[str, float]]) -> list[list[str]]:
    """Componentes conexos sin contar la dirección de las aristas (recorrido iterativo)."""
    vecinos: dict[str, dict[str, None]] = {nodo: {} for nodo in adyacencia}
    for origen, destinos in adyacencia.items():
        for destino in destinos:
            vecinos[origen][destino] = None
            vecinos.setdefault(destino, {})[origen] = None
    vistos: set[str] = set()
    grupos: list[list[str]] = []
    for inicio in vecinos:
        if inicio in vistos:
            continue
        vistos.add(inicio)
        grupo = [inicio]
        posicion = 0
        while posicion < len(grupo):
            for siguiente in vecinos[grupo[posicion]]:
                if siguiente not in vistos:
                    vistos.add(siguiente)
                    grupo.append(siguiente)
            posicion += 1
        grupos.append(grupo)
    return grupos


def _avisar_no_conexo(problema: ProblemaGrafo) -> list[Incidencia]:
    grupos = _grupos_conectados(problema.adyacencia)
    if len(grupos) < 2:
        return []
    descripcion = "; ".join(
        f"grupo {numero}: {listar(grupo, 3)}"
        for numero, grupo in enumerate(grupos[:3], start=1)
    )
    resto = f"; y {len(grupos) - 3} grupos más" if len(grupos) > 3 else ""
    return [
        crear_advertencia(
            "raíz",
            f"El grafo no es conexo: tiene {len(grupos):,} grupos de nodos sin aristas "
            f"entre sí ({descripcion}{resto}).",
            "Si no es a propósito, añade una arista que una los grupos; si lo es, "
            "los nodos de otro grupo serán inalcanzables (\"no existe ruta\").",
        )
    ]


# ---------------------------------------------------------------------------
# Optimización
# ---------------------------------------------------------------------------

_SUGERENCIA_EXPRESION = (
    "Usa solo números, las variables declaradas, los operadores + - * / // % ** y las "
    f"funciones {', '.join(FUNCIONES_PERMITIDAS)} (constantes: {', '.join(CONSTANTES_PERMITIDAS)})."
)


def _error_de_expresion(ubicacion: str, que: str, error: ErrorExpresion) -> Incidencia:
    return crear_error(ubicacion, f"{que} no es válida. {error}", _SUGERENCIA_EXPRESION)


def _error_de_variables(
    afectadas: list[tuple[object, str]], singular: str, plural: str, sugerencia: str
) -> Incidencia:
    """Un solo error para todas las variables con el mismo problema (hay hasta miles).

    Se ubica en la primera; ``singular`` y ``plural`` llevan ``{nombre}``/``{detalle}``
    y ``{cuantas}``/``{ejemplos}``.
    """
    nombre, detalle = str(afectadas[0][0]), afectadas[0][1]
    if len(afectadas) == 1:
        mensaje = singular.format(nombre=_nombre(nombre), detalle=detalle)
    else:
        ejemplos = ", ".join(
            f"{_nombre(str(n))} ({d})" for n, d in afectadas[:_MAX_EJEMPLOS]
        ) + (", …" if len(afectadas) > _MAX_EJEMPLOS else "")
        mensaje = plural.format(cuantas=f"{len(afectadas):,}", ejemplos=ejemplos)
    return crear_error(_ubicacion("variables", recortar(nombre, 60)), mensaje, sugerencia)


def _nombres_de_variables(
    variables: dict[str, Variable]
) -> tuple[list[str], list[Incidencia]]:
    """Los nombres de variable válidos y el error (uno solo) de los que no lo son."""
    validos: list[str] = []
    invalidos = 0
    primero: tuple[object, ErrorExpresion] | None = None
    for nombre in variables:
        try:
            validar_nombre_variable(nombre)
        except ErrorExpresion as error:
            invalidos += 1
            primero = primero or (nombre, error)
        else:
            validos.append(nombre)
    if primero is None:
        return validos, []
    nombre, error = primero
    resto = f" Otras {invalidos - 1:,} variables tienen un nombre no válido." if invalidos > 1 else ""
    ubicacion = _ubicacion("variables", recortar(str(nombre), 60))
    return validos, [
        crear_error(ubicacion, f"{error}{resto}", "Elige un nombre corto como x, y, x1 o precio.")
    ]


def _validar_rangos(variables: dict[str, Variable]) -> list[Incidencia]:
    """Variables con el mínimo mayor que el máximo o enteras sin ningún entero en su rango."""
    invertidas: list[tuple[object, str]] = []
    sin_enteros: list[tuple[object, str]] = []
    for nombre, variable in variables.items():
        minimo, maximo = variable.min, variable.max
        if minimo > maximo:
            invertidas.append((nombre, f"{minimo:g} > {maximo:g}"))
        elif variable.tipo == "entero" and math.ceil(minimo) > math.floor(maximo):
            sin_enteros.append((nombre, f"entre {minimo:g} y {maximo:g}"))
    errores = []
    if invertidas:
        errores.append(
            _error_de_variables(
                invertidas,
                "La variable {nombre} tiene el mínimo mayor que el máximo ({detalle}).",
                "Hay {cuantas} variables con el mínimo mayor que el máximo, por ejemplo {ejemplos}.",
                "Corrige los límites: el mínimo no puede ser mayor que el máximo.",
            )
        )
    if sin_enteros:
        errores.append(
            _error_de_variables(
                sin_enteros,
                "La variable entera {nombre} no admite ningún número entero {detalle}.",
                "Hay {cuantas} variables enteras cuyo rango no contiene ningún número "
                "entero, por ejemplo {ejemplos}.",
                'Amplía el rango para que incluya un número entero o usa el tipo "real".',
            )
        )
    return errores


def _validar_expresiones(p: ProblemaOptimizacion, nombres: list[str]) -> list[Incidencia]:
    """Compila la función y las restricciones (las restricciones solo si no son demasiadas)."""
    errores = []
    try:
        compilar_funcion(p.funcion, nombres)
    except ErrorExpresion as error:
        errores.append(_error_de_expresion("funcion_objetivo", "La función objetivo", error))
    if len(p.restricciones) > MAX_RESTRICCIONES:
        errores.append(
            crear_error(
                "restricciones",
                f"Hay {len(p.restricciones):,} restricciones y el máximo permitido es "
                f"{MAX_RESTRICCIONES}.",
                "Elimina las que sobren o combínalas en menos condiciones.",
            )
        )
        return errores
    for indice, texto in enumerate(p.restricciones):
        try:
            compilar_restriccion(texto, nombres)
        except ErrorExpresion as error:
            que = f'La restricción "{recortar(str(texto), 40)}"'
            errores.append(_error_de_expresion(f"restricciones[{indice}]", que, error))
    return errores


def _validar_parametros(parametros: ParametrosGA) -> list[Incidencia]:
    """Población, generaciones, probabilidades, elitismo y evaluaciones totales."""
    errores = []
    poblacion, generaciones = parametros.poblacion, parametros.generaciones
    if poblacion < 2:
        errores.append(
            crear_error(
                "parametros.poblacion",
                f"La población debe tener al menos 2 individuos (vale {poblacion:,}).",
                "Usa una población de 2 o más individuos, por ejemplo 60.",
            )
        )
    if generaciones < 1:
        errores.append(
            crear_error(
                "parametros.generaciones",
                f"El número de generaciones debe ser al menos 1 (vale {generaciones:,}).",
                "Usa 1 o más generaciones, por ejemplo 120.",
            )
        )
    for campo, nombre in (("prob_cruce", "de cruce"), ("prob_mutacion", "de mutación")):
        valor = getattr(parametros, campo)
        if not 0 <= valor <= 1:  # también falla con NaN
            errores.append(
                crear_error(
                    f"parametros.{campo}",
                    f"La probabilidad {nombre} debe estar entre 0 y 1 (vale {valor:g}).",
                    "Escribe un número entre 0 y 1, por ejemplo 0.8.",
                )
            )
    # Con una población inválida el elitismo no tiene contra qué compararse.
    if poblacion >= 2 and not 0 <= parametros.elitismo < poblacion:
        errores.append(
            crear_error(
                "parametros.elitismo",
                f"El elitismo debe estar entre 0 y {poblacion - 1:,} (menor que la "
                f"población, que es {poblacion:,}); vale {parametros.elitismo:,}.",
                "El elitismo es cuántos de los mejores individuos pasan sin cambios a la "
                "siguiente generación; por ejemplo 2.",
            )
        )
    if poblacion > 0 and generaciones > 0 and poblacion * generaciones > MAX_EVALUACIONES:
        errores.append(
            crear_error(
                "parametros",
                f"La población ({poblacion:,}) por las generaciones ({generaciones:,}) son "
                f"{poblacion * generaciones:,} evaluaciones y el máximo permitido es "
                f"{MAX_EVALUACIONES:,}.",
                "Reduce la población o el número de generaciones.",
            )
        )
    return errores


def _validar_optimizacion(p: ProblemaOptimizacion) -> list[Incidencia]:
    """Reglas de una optimización: nombres, rangos, expresiones y parámetros (errores)."""
    nombres, incidencias = _nombres_de_variables(p.variables)
    incidencias += _validar_rangos(p.variables)
    incidencias += _validar_expresiones(p, nombres)
    incidencias += _validar_parametros(p.parametros)
    if len(p.variables) > MAX_VARIABLES:
        incidencias.append(
            crear_advertencia(
                "variables",
                f"El problema tiene {len(p.variables):,} variables; con más de {MAX_VARIABLES} "
                "el espacio de búsqueda crece mucho y el algoritmo genético necesita más "
                "población y generaciones para converger.",
                "Si el resultado no convence, aumenta la población y las generaciones o "
                "reduce las variables.",
            )
        )
    return incidencias


def _validar_paisaje(p: ProblemaPaisaje) -> list[Incidencia]:
    """Un paisaje ya normalizado: un valor por estado y parámetros del genético válidos."""
    errores = _validar_parametros(p.parametros)
    esperados = estados_esperados(p.dominio_min, p.dominio_max, p.paso)
    if p.n != esperados:
        errores.append(
            crear_error(
                "valores_objetivo",
                f"El dominio tiene {esperados} estados pero hay {p.n} valores objetivo.",
                "Escribe exactamente un valor por estado.",
            )
        )
    return errores


@_sin_excepciones
def validar_problema(p: Problema) -> list[Incidencia]:
    """Valida un problema ya normalizado.

    Para un grafo comprueba los límites de tamaño (error), los bucles, los
    costos negativos y la conexidad (advertencias). **Quita los bucles del
    problema** (es lo único que modifica): no aportan nada a la búsqueda.
    Para una optimización compila la función y las restricciones con el parser
    seguro y comprueba los nombres y rangos de las variables y los parámetros
    del genético (errores), y avisa si hay más de ``MAX_VARIABLES`` variables.
    Los laberintos no tienen reglas aquí.
    """
    if isinstance(p, ProblemaOptimizacion):
        return _validar_optimizacion(p)
    if isinstance(p, ProblemaPaisaje):
        return _validar_paisaje(p)
    if not isinstance(p, ProblemaGrafo):
        return []
    adyacencia = p.adyacencia
    aristas = sum(len(destinos) for destinos in adyacencia.values())
    errores = _errores_de_limites(len(adyacencia), aristas, "raíz")
    if not errores:
        # Los destinos sin entrada propia también son nodos.
        nodos = set(adyacencia).union(*adyacencia.values())
        errores = _errores_de_limites(len(nodos), aristas, "raíz")
    if errores:
        return errores
    return _quitar_bucles(p) + _avisar_costos_negativos(p) + _avisar_no_conexo(p)


# ---------------------------------------------------------------------------
# validar_seleccion
# ---------------------------------------------------------------------------

def _seleccion_de_grafo(
    p: ProblemaGrafo, campo: str, etiqueta: str, valor: object
) -> list[Incidencia]:
    if valor is None:
        return [
            crear_error(campo, f"Falta elegir el nodo {etiqueta}.", "Elige un nodo de la lista.")
        ]
    if isinstance(valor, str):
        if valor in p.adyacencia:
            return []
        mensaje = f"El nodo {etiqueta} {_nombre(valor)} no existe en el grafo."
    else:
        mensaje = (
            f"El nodo {etiqueta} debe ser el nombre de un nodo (texto), pero es "
            f"{_valor(valor)}."
        )
    return [
        crear_error(
            campo,
            mensaje,
            "Elige uno de los nodos del grafo: " + listar(list(p.adyacencia)) + ".",
        )
    ]


def _como_celda(valor: object) -> tuple[int, int] | None:
    """``(fila, columna)`` si el valor es una pareja de enteros (tupla o lista)."""
    if (
        isinstance(valor, (tuple, list))
        and len(valor) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in valor)
    ):
        return valor[0], valor[1]
    return None


def _seleccion_de_laberinto(
    p: ProblemaLaberinto, campo: str, etiqueta: str, valor: object
) -> list[Incidencia]:
    if valor is None:
        return [crear_error(campo, f"Falta elegir la celda {etiqueta}.", "Indica fila y columna.")]
    celda = _como_celda(valor)
    if celda is None:
        return [
            crear_error(
                campo,
                f"La celda {etiqueta} debe ser una pareja (fila, columna) de números "
                f"enteros, pero es {_valor(valor)}.",
                "Por ejemplo (0, 0) para la esquina superior izquierda.",
            )
        ]
    fila, columna = celda
    matriz = p.matriz
    posicion = f"({_valor(fila)}, {_valor(columna)})"
    if not (0 <= fila < len(matriz) and 0 <= columna < len(matriz[fila])):
        columnas = len(matriz[0]) if matriz else 0
        return [
            crear_error(
                campo,
                f"La celda {etiqueta} {posicion} está fuera del laberinto, que "
                f"tiene {_plural(len(matriz), 'fila', 'filas')} y "
                f"{_plural(columnas, 'columna', 'columnas')}.",
                "Las filas y columnas se numeran desde 0.",
            )
        ]
    if matriz[fila][columna] == 1:
        return [
            crear_error(
                campo,
                f"La celda {etiqueta} {posicion} es una pared.",
                "Elige una celda libre (valor 0).",
            )
        ]
    return []


@_sin_excepciones
def validar_seleccion(p: Problema, inicio: object, objetivo: object) -> list[Incidencia]:
    """Valida el inicio y el objetivo elegidos, antes de ejecutar un algoritmo.

    En un grafo deben ser nodos que existan; en un laberinto, celdas
    ``(fila, columna)`` dentro de la matriz y que no sean una pared. Inicio y
    objetivo pueden coincidir. Un objetivo inalcanzable no es un error.
    """
    if isinstance(p, ProblemaGrafo):
        comprobar = _seleccion_de_grafo
    elif isinstance(p, ProblemaLaberinto):
        comprobar = _seleccion_de_laberinto
    else:
        return []
    return comprobar(p, "inicio", "inicial", inicio) + comprobar(
        p, "objetivo", "objetivo", objetivo
    )
