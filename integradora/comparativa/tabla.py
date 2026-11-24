"""Ejecución de la comparativa (con medición de tiempos) y su tabla resumen (diseño §6.4 y §9).

``ejecutar_comparativa`` corre cada algoritmo elegido sobre el mismo problema. De cada
uno devuelve el resultado de una corrida que registra los pasos (la que sirve para las
tablas de iteraciones) con el tiempo medido aparte: la mediana de varias corridas sin
registro, para no medir el costo de armar la tabla de pasos.

``tabla_comparativa`` resume esos resultados en una fila por algoritmo.

Alrededor de eso viven las piezas que dicen qué tan comparables son los resultados y bajo
qué condiciones se obtuvieron: la memoria de pico de una corrida (``memoria_pico_kib``, una
métrica complementaria al tiempo), la huella del problema (``huella_del_problema``), la
revisión de que los resultados se pueden comparar (``comparables``) y el registro de las
condiciones del experimento (``registro_de_condiciones``).
"""
import dataclasses
import hashlib
import math
import statistics
import time
import tracemalloc
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

import pandas as pd

from integradora.busqueda import ALGORITMOS
from integradora.busqueda.espacio import EspacioBusqueda, Estado
from integradora.busqueda.resultado import ResultadoBusqueda, describir_estado, formatear_numero
from integradora.datos.modelos import (
    Problema,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ProblemaPaisaje,
)

# Corridas cronometradas por algoritmo, como mucho, y las que se hacen como mínimo aunque
# se pase del presupuesto de tiempo (la mediana de menos de tres corridas no dice mucho).
REPETICIONES_POR_DEFECTO = 20
PRESUPUESTO_POR_DEFECTO_S = 2.0
MIN_CORRIDAS = 3

# Una ruta de más estados que ``MAX_ESTADOS_RUTA`` se abrevia: sus primeros y últimos
# ``ESTADOS_A_CADA_LADO`` estados y puntos suspensivos en medio.
MAX_ESTADOS_RUTA = 25
ESTADOS_A_CADA_LADO = 10
SEPARADOR_DE_RUTA = " → "
SIN_RUTA = "—"

COLUMNAS = [
    "Algoritmo",
    "¿Encontró ruta?",
    "Ruta",
    "Costo",
    "Pasos",
    "Expansiones",
    "Generados",
    "Tiempo (ms)",
    "Memoria pico (KiB)",
]


def ejecutar_comparativa(
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    algoritmos: list[str],
    repeticiones: int = REPETICIONES_POR_DEFECTO,
    *,
    presupuesto_s: float = PRESUPUESTO_POR_DEFECTO_S,
    medir_memoria: bool = True,
) -> list[ResultadoBusqueda]:
    """Ejecuta cada algoritmo de ``algoritmos`` de ``inicio`` a ``objetivo`` y mide su tiempo.

    Devuelve un resultado por algoritmo, en el orden de ``algoritmos`` y sin repetidos.
    Cada algoritmo corre primero una vez con ``registrar=True`` (esa corrida también lo
    calienta) y su resultado es el que se devuelve. Después corre hasta ``repeticiones``
    veces con ``registrar=False``, cronometradas con ``time.perf_counter``; la mediana de
    esas corridas es el ``tiempo_s`` del resultado (siempre mayor que cero).

    Si las corridas cronometradas de un algoritmo suman más de ``presupuesto_s`` segundos
    y ya se hicieron al menos tres, no se repite más. Entonces la mediana sale de menos de
    ``repeticiones`` corridas y el resultado lleva, al final de sus ``notas``, una nota que
    lo dice. Si se hacen todas las corridas (también si ``repeticiones`` es menor que 3)
    no hay nota.

    Con ``medir_memoria`` (por defecto) cada algoritmo corre una vez más, aparte y sin
    registrar pasos, para medir su memoria de pico (``memoria_kib``): esa corrida no entra
    en el tiempo, porque ``tracemalloc`` la haría más lenta. Cada resultado lleva además el
    ``inicio``, el ``objetivo`` y la ``huella`` del problema, que ``comparables`` revisa.

    Lanza ``ValueError`` si ``repeticiones`` es menor que 1 o si algún nombre de
    ``algoritmos`` no está en ``ALGORITMOS``, antes de correr nada. No captura nada de lo
    que lanza un algoritmo (p. ej. Greedy y A* sin h(n)): quien llama decide qué hacer.
    """
    if repeticiones < 1:
        raise ValueError(f"repeticiones debe ser al menos 1, no {repeticiones}.")
    nombres = list(dict.fromkeys(algoritmos))
    desconocidos = [nombre for nombre in nombres if nombre not in ALGORITMOS]
    if desconocidos:
        raise ValueError(
            f"No existe el algoritmo {', '.join(map(repr, desconocidos))}. "
            f"Los válidos son: {', '.join(ALGORITMOS)}."
        )
    huella = huella_del_problema(espacio)
    return [
        dataclasses.replace(
            _medir(
                ALGORITMOS[nombre].funcion, espacio, inicio, objetivo, repeticiones,
                presupuesto_s, medir_memoria,
            ),
            inicio=inicio,
            objetivo=objetivo,
            huella=huella,
        )
        for nombre in nombres
    ]


def _medir(
    funcion: Callable[..., ResultadoBusqueda],
    espacio: EspacioBusqueda,
    inicio: Estado,
    objetivo: Estado,
    repeticiones: int,
    presupuesto_s: float,
    medir_memoria: bool,
) -> ResultadoBusqueda:
    """El resultado de una corrida con pasos, con la mediana de las corridas sin ellos."""
    resultado = funcion(espacio, inicio, objetivo, registrar=True)
    duraciones: list[float] = []
    acumulado = 0.0
    for _ in range(repeticiones):
        antes = time.perf_counter()
        funcion(espacio, inicio, objetivo, registrar=False)
        duraciones.append(time.perf_counter() - antes)
        acumulado += duraciones[-1]
        if acumulado > presupuesto_s and len(duraciones) >= MIN_CORRIDAS:
            break

    notas = list(resultado.notas)
    if len(duraciones) < repeticiones:
        notas.append(
            f"Tiempo: mediana de {len(duraciones)} corridas "
            f"(límite de {formatear_numero(presupuesto_s)} s)"
        )
    # Si el reloj no distingue la corrida de cero, se informa su resolución: nunca "0 ms".
    resolucion = time.get_clock_info("perf_counter").resolution
    mediana = max(statistics.median(duraciones), resolucion)
    memoria = (
        memoria_pico_kib(lambda: funcion(espacio, inicio, objetivo, registrar=False))
        if medir_memoria
        else None
    )
    return dataclasses.replace(resultado, tiempo_s=mediana, notas=notas, memoria_kib=memoria)


def memoria_pico_kib(ejecutar: Callable[[], object]) -> float:
    """La memoria de pico, en KiB, que asigna Python mientras corre ``ejecutar()``.

    Usa ``tracemalloc``: mide lo que Python asigna de más sobre lo que ya había al empezar
    (no la memoria del proceso), así que sirve para comparar algoritmos entre sí y no como
    cifra absoluta. Lo que devuelve ``ejecutar`` se descarta. ``tracemalloc`` se enciende
    solo durante la medición (si ya estaba encendido, se deja encendido) y el error de
    ``ejecutar``, si lo hay, se propaga.
    """
    ya_encendido = tracemalloc.is_tracing()
    if not ya_encendido:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base, _ = tracemalloc.get_traced_memory()
        ejecutar()
        _, pico = tracemalloc.get_traced_memory()
    finally:
        if not ya_encendido:
            tracemalloc.stop()
    return max(pico - base, 0) / 1024


def tabla_comparativa(resultados: list[ResultadoBusqueda]) -> pd.DataFrame:
    """Una fila por resultado, en el mismo orden, con las columnas de ``COLUMNAS``.

    ``Ruta`` une los estados con ``→`` y se abrevia si pasa de ``MAX_ESTADOS_RUTA`` estados;
    sin ruta vale ``—``. ``Pasos`` son las aristas de la ruta. Lo que no existe (el costo, los
    pasos, el tiempo o la memoria de un resultado sin ruta o sin medir) queda como ``NaN`` o
    ``<NA>``.
    Los tipos de las columnas son siempre los mismos, también sin filas, para que la tabla
    se pueda serializar con Arrow (``st.dataframe``): ``Pasos`` es ``Int64`` (admite ``<NA>``).
    """
    columnas = {
        "Algoritmo": pd.Series([res.algoritmo for res in resultados], dtype=object),
        "¿Encontró ruta?": pd.Series(
            ["Sí" if res.encontrada else "No" for res in resultados], dtype=object
        ),
        "Ruta": pd.Series([_texto_de_ruta(res.ruta) for res in resultados], dtype=object),
        "Costo": pd.Series(
            [math.nan if res.costo is None else res.costo for res in resultados], dtype="float64"
        ),
        "Pasos": pd.Series(
            [len(res.ruta) - 1 if res.ruta else None for res in resultados], dtype="Int64"
        ),
        "Expansiones": pd.Series([res.expansiones for res in resultados], dtype="int64"),
        "Generados": pd.Series([res.generados for res in resultados], dtype="int64"),
        "Tiempo (ms)": pd.Series(
            [math.nan if res.tiempo_s is None else res.tiempo_s * 1000 for res in resultados],
            dtype="float64",
        ),
        "Memoria pico (KiB)": pd.Series(
            [math.nan if res.memoria_kib is None else res.memoria_kib for res in resultados],
            dtype="float64",
        ),
    }
    return pd.DataFrame(columnas, columns=COLUMNAS)


def _texto_de_ruta(ruta: list[Estado] | None) -> str:
    """Los estados de ``ruta`` unidos con flechas; ``—`` si no hay ruta."""
    if not ruta:
        return SIN_RUTA
    nombres = [describir_estado(estado) for estado in ruta]
    if len(nombres) > MAX_ESTADOS_RUTA:
        principio = nombres[:ESTADOS_A_CADA_LADO]
        final = nombres[-ESTADOS_A_CADA_LADO:]
        nombres = [*principio, "…", *final]
    return SEPARADOR_DE_RUTA.join(nombres)


# ---------------------------------------------------------------------------
# ¿Se pueden comparar estos resultados?
# ---------------------------------------------------------------------------

def huella_del_problema(espacio: EspacioBusqueda | None) -> str | None:
    """Una cadena corta que identifica el grafo o laberinto: sus estados, vecinos y costos.

    Dos espacios con las mismas aristas (o la misma matriz) dan la misma huella; cualquier
    diferencia en un estado, una arista o un costo la cambia. No depende del inicio ni del
    objetivo, que se comparan aparte. Un ``espacio`` que no se puede recorrer (``None`` o
    algo que no es un espacio de búsqueda) no tiene huella: devuelve ``None``.
    """
    try:
        descripcion = [
            (repr(estado), [(repr(vecino), costo) for vecino, costo in espacio.vecinos(estado)])
            for estado in espacio.estados()
        ]
    except (AttributeError, TypeError):
        return None
    return hashlib.blake2b(repr(descripcion).encode("utf-8"), digest_size=8).hexdigest()


def comparables(
    resultados: Sequence[ResultadoBusqueda], criterio: str | None = None
) -> tuple[bool, list[str]]:
    """Si ``resultados`` se pueden comparar entre sí y, si no, por qué (una frase por motivo).

    No se pueden comparar los que vienen de problemas distintos (otra ``huella``), parten de
    inicios distintos o buscan objetivos distintos; ni los que repiten un algoritmo. Tampoco
    se compara el tiempo cuando unos resultados lo tienen medido y otros no (se revisa si
    ``criterio`` es ``None`` o ``"tiempo"``: para el costo o los pasos no importa). Lo que
    un resultado no dice de sí mismo (sin ``inicio`` ni ruta, por ejemplo) no se compara.
    Una lista vacía no se puede comparar; con un solo resultado no hay nada que mezclar.
    """
    if not resultados:
        return False, ["No hay resultados que comparar."]
    motivos = [
        f"El algoritmo {nombre} aparece más de una vez."
        for nombre, veces in Counter(res.algoritmo for res in resultados).items()
        if veces > 1
    ]
    inicios = _distintos(_inicio_de(res) for res in resultados)
    if len(inicios) > 1:
        motivos.append(f"Los resultados parten de inicios distintos: {_unir(inicios)}.")
    objetivos = _distintos(_objetivo_de(res) for res in resultados)
    if len(objetivos) > 1:
        motivos.append(f"Los resultados buscan objetivos distintos: {_unir(objetivos)}.")
    if len(_distintos(res.huella for res in resultados)) > 1:
        motivos.append(
            "Los resultados vienen de problemas distintos: no son el mismo grafo o laberinto."
        )
    medidos = [res.tiempo_s is not None for res in resultados]
    if criterio in (None, "tiempo") and any(medidos) and not all(medidos):
        motivos.append(
            "Algunos resultados tienen el tiempo medido y otros no: el tiempo no se puede "
            "comparar entre ellos."
        )
    return not motivos, motivos


def _inicio_de(res: ResultadoBusqueda) -> Estado | None:
    """El inicio anotado o, si no hay, el primer estado de la ruta."""
    if res.inicio is not None:
        return res.inicio
    return res.ruta[0] if res.ruta else None


def _objetivo_de(res: ResultadoBusqueda) -> Estado | None:
    """El objetivo anotado o, si no hay, el último estado de la ruta."""
    if res.objetivo is not None:
        return res.objetivo
    return res.ruta[-1] if res.ruta else None


def _distintos(valores) -> list:
    """Los valores que no son ``None``, sin repetir y en el orden en que aparecen."""
    return list(dict.fromkeys(valor for valor in valores if valor is not None))


def _unir(estados: list) -> str:
    """``A``, ``A y B``, ``A, B y C``, con los estados escritos para un mensaje."""
    nombres = [describir_estado(estado) for estado in estados]
    if len(nombres) < 2:
        return "".join(nombres)
    return f"{', '.join(nombres[:-1])} y {nombres[-1]}"


# ---------------------------------------------------------------------------
# Condiciones del experimento
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Condicion:
    """Una condición bajo la que se hizo la comparación (``Inicio: A``, ``Semillas: 42``).

    ``compartida`` es cierta si todos los algoritmos corrieron bajo ese mismo valor; falsa
    si solo la usan algunos (la heurística la usan Greedy y A*, no BFS ni DFS).
    """

    nombre: str
    valor: str
    compartida: bool


_SIN_ELEGIR = "sin elegir"
_SOLO_GREEDY_Y_ASTAR = "solo la usan Greedy y A*"


def registro_de_condiciones(
    problema: Problema,
    inicio: Estado | None = None,
    objetivo: Estado | None = None,
    *,
    repeticiones: int = REPETICIONES_POR_DEFECTO,
    presupuesto_s: float = PRESUPUESTO_POR_DEFECTO_S,
    semillas: Sequence[int] = (),
) -> list[Condicion]:
    """Las condiciones de una comparación sobre ``problema``, listas para mostrar o exportar.

    Para un grafo, árbol o laberinto: el inicio y el objetivo (``sin elegir`` si no se dan),
    la dirección del grafo, los costos que se usaron (``costo unitario asumido`` si el grafo
    no declaraba costos), la heurística y de qué objetivo es, los movimientos y el costo del
    laberinto, y cómo se midieron el tiempo (``repeticiones`` y ``presupuesto_s``) y la
    memoria. Para una optimización o un paisaje: qué se busca, la función o el dominio, los
    parámetros del genético y las ``semillas`` (la del archivo si no se dan).

    Lanza ``TypeError`` si ``problema`` no es ninguno de esos tipos.
    """
    if isinstance(problema, ProblemaGrafo):
        return [
            *_inicio_y_objetivo(inicio, objetivo),
            Condicion("Dirección", "dirigido" if problema.dirigido else "no dirigido", True),
            Condicion("Costos", _costos_del_grafo(problema), True),
            Condicion("Heurística", _heuristica_del_grafo(problema, objetivo), False),
            *_medicion(repeticiones, presupuesto_s),
        ]
    if isinstance(problema, ProblemaLaberinto):
        return [
            *_inicio_y_objetivo(inicio, objetivo),
            Condicion("Movimientos", _movimientos_del_laberinto(problema), True),
            Condicion("Costo del movimiento", _costo_del_laberinto(problema), True),
            Condicion("Heurística", _heuristica_del_laberinto(problema), False),
            *_medicion(repeticiones, presupuesto_s),
        ]
    if isinstance(problema, (ProblemaOptimizacion, ProblemaPaisaje)):
        return [
            Condicion("Se busca", "maximizar" if problema.objetivo == "max" else "minimizar", True),
            *_descripcion_de_optimizacion(problema),
            *_parametros_del_genetico(problema, semillas),
        ]
    raise TypeError(
        f"No se pueden registrar las condiciones de un {type(problema).__name__}: se esperaba "
        "un grafo, un laberinto, un problema de optimización o un paisaje."
    )


def _inicio_y_objetivo(inicio: Estado | None, objetivo: Estado | None) -> list[Condicion]:
    return [
        Condicion("Inicio", _SIN_ELEGIR if inicio is None else describir_estado(inicio), True),
        Condicion("Objetivo", _SIN_ELEGIR if objetivo is None else describir_estado(objetivo), True),
    ]


def _costos_del_grafo(problema: ProblemaGrafo) -> str:
    if not problema.ponderado:
        return "costo unitario asumido: el grafo no declaraba costos, cada arista cuesta 1"
    if problema.tiene_costos_negativos:
        return "los del archivo (hay aristas con costo negativo)"
    return "los del archivo"


def _heuristica_del_grafo(problema: ProblemaGrafo, objetivo: Estado | None) -> str:
    if problema.heuristica is None:
        return "no hay h(n) en el archivo: Greedy y A* no se pueden ejecutar"
    declarada = problema.heuristica.objetivo
    if objetivo is None or describir_estado(objetivo) == declarada:
        return f"h(n) declarada para el objetivo {declarada}; {_SOLO_GREEDY_Y_ASTAR}"
    return (
        f"la h(n) del archivo es de otro objetivo ({declarada}), no del objetivo "
        f"{describir_estado(objetivo)}: Greedy y A* no se pueden ejecutar"
    )


def _movimientos_del_laberinto(problema: ProblemaLaberinto) -> str:
    if problema.movimientos == 8:
        return "8 (con diagonales)"
    return "4 (arriba, abajo, izquierda y derecha)"


def _costo_del_laberinto(problema: ProblemaLaberinto) -> str:
    recto = formatear_numero(problema.costo_movimiento)
    if problema.movimientos == 8:
        return f"recto {recto}, diagonal {formatear_numero(problema.costo_de_diagonal)}"
    return f"{recto} por movimiento"


def _heuristica_del_laberinto(problema: ProblemaLaberinto) -> str:
    distancia = "Chebyshev" if problema.movimientos == 8 else "Manhattan"
    return (
        f"distancia {distancia} × costo mínimo por movimiento, derivada del laberinto; "
        f"{_SOLO_GREEDY_Y_ASTAR}"
    )


def _medicion(repeticiones: int, presupuesto_s: float) -> list[Condicion]:
    corridas = "corrida" if repeticiones == 1 else "corridas"
    return [
        Condicion(
            "Repeticiones de tiempo",
            f"hasta {repeticiones} {corridas} por algoritmo, con un límite de "
            f"{formatear_numero(presupuesto_s)} s",
            True,
        ),
        Condicion(
            "Medición de tiempo",
            "mediana de corridas sin registro de pasos (time.perf_counter); la primera "
            "corrida, con registro de pasos, solo calienta",
            True,
        ),
        Condicion(
            "Medición de memoria",
            "pico de una corrida aparte, sin registro de pasos (tracemalloc), en KiB; es "
            "complementaria al tiempo",
            True,
        ),
    ]


def _descripcion_de_optimizacion(problema: ProblemaOptimizacion | ProblemaPaisaje) -> list[Condicion]:
    if isinstance(problema, ProblemaPaisaje):
        dominio = (
            f"x de {formatear_numero(problema.dominio_min)} a {formatear_numero(problema.dominio_max)}, "
            f"paso {formatear_numero(problema.paso)} ({len(problema.valores)} estados)"
        )
        return [Condicion("Dominio", dominio, True)]
    variables = ", ".join(
        f"{nombre} ∈ [{formatear_numero(v.min)}, {formatear_numero(v.max)}]"
        + (" (entera)" if v.tipo == "entero" else "")
        for nombre, v in problema.variables.items()
    )
    return [
        Condicion("Función objetivo", problema.funcion, True),
        Condicion("Variables", variables, True),
        Condicion("Restricciones", "; ".join(problema.restricciones) or "ninguna", True),
    ]


def _parametros_del_genetico(
    problema: ProblemaOptimizacion | ProblemaPaisaje, semillas: Sequence[int]
) -> list[Condicion]:
    parametros = problema.parametros
    return [
        Condicion("Población", str(parametros.poblacion), True),
        Condicion("Generaciones", str(parametros.generaciones), True),
        Condicion("Prob. de cruce", formatear_numero(parametros.prob_cruce), True),
        Condicion("Prob. de mutación", formatear_numero(parametros.prob_mutacion), True),
        Condicion("Elitismo", str(parametros.elitismo), True),
        Condicion(
            "Semillas", ", ".join(str(s) for s in semillas) or str(parametros.semilla), True
        ),
    ]
