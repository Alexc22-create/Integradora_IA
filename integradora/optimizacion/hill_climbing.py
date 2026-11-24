"""Hill Climbing (ascenso de colina) con movimientos laterales y reinicios aleatorios.

El algoritmo mira solo a los vecinos del estado actual, evalúa **cada movimiento** y toma
el mejor según el modo (``max`` o ``min``). No lleva ningún costo acumulado:

* **Grafo.** La evaluación de un movimiento A→B es el número escrito en esa arista
  (``f(A, B) = 2``), nunca la suma de un camino. ``valor_actual`` es la evaluación del
  movimiento con que se llegó al estado; al empezar o reiniciar no hay ninguno (``None``) y
  el primer movimiento se toma siempre (``movimiento inicial``).
* **Paisaje discreto** (``ProblemaPaisaje``). Los vecinos de ``x`` son ``x ± paso`` y la
  evaluación de un movimiento es el valor de la función en el vecino. ``valor_actual`` parte
  del valor del estado inicial.

En cada paso:

* **mejora**: el mejor vecino es estrictamente mejor que ``valor_actual``;
* **lateral**: es igual (solo con ``laterales`` y mientras lleve menos de ``max_laterales``
  laterales seguidos; el contador se pone en cero con cada mejora);
* **óptimo local**: ninguna de las dos. Si quedan reinicios se salta a un estado aleatorio
  distinto (fila ``reinicio``) y empieza una corrida nueva; si no, termina.

Ante un empate entre vecinos se elige el primero en el orden del archivo (en el paisaje,
primero ``x - paso`` y luego ``x + paso``). La semilla fija los reinicios y el inicio
aleatorio, así que la corrida es determinista. ``max_iteraciones`` cuenta los pasos de toda
la ejecución, reinicios incluidos; las filas ``reinicio`` y ``fin`` no cuentan como pasos.
"""
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Literal

import pandas as pd

from integradora.busqueda.resultado import formatear_numero
from integradora.datos.modelos import ProblemaGrafo, ProblemaPaisaje

TIPOS_DE_MOVIMIENTO = ("movimiento inicial", "mejora", "lateral", "óptimo local", "reinicio", "fin")

COLUMNAS_HC = [
    "Paso",
    "Reinicio",
    "Estado",
    "Vecinos evaluados",
    "Movimiento elegido",
    "Tipo de movimiento",
    "Valor actual",
    "Mejor valor conocido",
]

_MIN_TIEMPO_S = 1e-9  # evita un tiempo de 0 con relojes de poca resolución
_SIN_DATO = "—"


@dataclass
class ParametrosHC:
    """Parámetros de Hill Climbing (los valores por omisión son los del plan)."""

    modo: Literal["max", "min"] = "max"
    laterales: bool = True
    max_laterales: int = 5
    max_reinicios: int = 5
    max_iteraciones: int = 100
    semilla: int = 42


@dataclass
class FilaHC:
    """Una fila de la tabla de seguimiento.

    ``valor_actual`` es la evaluación del movimiento con que se llegó a ``estado`` (``None``
    si no hay: inicio o reinicio en un grafo) y ``mejor_valor`` el mejor valor conocido
    después de este paso. ``movimiento`` es el estado elegido (``None`` si no se mueve).
    """

    paso: int
    reinicio: int
    estado: object
    vecinos_evaluados: list[tuple[object, float]]
    movimiento: object
    tipo: str
    valor_actual: float | None
    mejor_valor: float | None


@dataclass(kw_only=True)
class ResultadoHC:
    """Lo que dejó una ejecución de Hill Climbing.

    ``orden_visita`` lista cada estado al llegar a él (inicio, destinos de los movimientos y
    saltos de reinicio). ``ruta`` es la trayectoria completa de la corrida que alcanzó
    ``mejor_valor``. ``evaluaciones`` cuenta cada valor de la función que se leyó (los
    vecinos de cada paso y, en un paisaje, el valor de cada estado inicial).
    ``optimo_global`` es el mejor valor posible del problema (máximo o mínimo de las
    evaluaciones): sirve solo para informar si el algoritmo se quedó en un óptimo local.
    """

    algoritmo: str = "Hill Climbing"
    modo: str
    filas: list[FilaHC]
    orden_visita: list
    ruta: list
    mejor_estado: object
    mejor_valor: float | None
    reinicios: int
    iteraciones: int
    evaluaciones: int
    tiempo_s: float
    condicion_terminacion: str
    objetivo_alcanzado: bool | None
    optimo_global: float | None
    semilla: int
    notas: list[str]


# ---------------------------------------------------------------------------
# Validación
# ---------------------------------------------------------------------------

def _es_entero(valor: object) -> bool:
    return isinstance(valor, int) and not isinstance(valor, bool)


def _validar_parametros(parametros: ParametrosHC) -> None:
    if parametros.modo not in ("max", "min"):
        raise ValueError(f'El modo debe ser "max" o "min" (vale {parametros.modo!r}).')
    if not isinstance(parametros.laterales, bool):
        raise ValueError(f"El parámetro 'laterales' debe ser verdadero o falso (vale {parametros.laterales!r}).")
    for nombre, valor, minimo in (
        ("max_laterales", parametros.max_laterales, 0),
        ("max_reinicios", parametros.max_reinicios, 0),
        ("max_iteraciones", parametros.max_iteraciones, 1),
    ):
        if not _es_entero(valor) or valor < minimo:
            raise ValueError(
                f"El parámetro '{nombre}' debe ser un número entero mayor o igual que {minimo} "
                f"(vale {valor!r})."
            )
    if not _es_entero(parametros.semilla):
        raise ValueError(f"La semilla debe ser un número entero (vale {parametros.semilla!r}).")


# ---------------------------------------------------------------------------
# Núcleo común
# ---------------------------------------------------------------------------

def _ascender(
    *,
    parametros: ParametrosHC,
    inicio: object,
    vecinos_de: Callable[[object], list[tuple[object, float]]],
    valor_inicial: Callable[[object], float | None],
    candidatos_de_reinicio: Callable[[object], list],
    es_objetivo: Callable[[object], bool],
    con_objetivo: bool,
    optimo_global: float | None,
    notas: list[str],
) -> ResultadoHC:
    """Ejecuta Hill Climbing con los vecinos y la evaluación que le inyecta cada fachada."""
    reloj = time.perf_counter()
    rng = random.Random(parametros.semilla)
    maximizar = parametros.modo == "max"

    def es_mejor(a: float, b: float) -> bool:
        return a > b if maximizar else a < b

    filas: list[FilaHC] = []
    estado = inicio
    valor_actual = valor_inicial(inicio)
    evaluaciones = 0 if valor_actual is None else 1
    trayectorias: list[list] = [[inicio]]
    orden: list = [inicio]
    mejor_valor = valor_actual  # en un grafo no hay mejor valor hasta el primer movimiento
    mejor_estado = inicio if valor_actual is not None else None
    corrida_del_mejor = 0
    reinicios = 0
    iteraciones = 0
    laterales_seguidos = 0
    condicion = ""

    def agregar(vecinos: list, movimiento: object, tipo: str) -> None:
        filas.append(
            FilaHC(len(filas) + 1, reinicios, estado, vecinos, movimiento, tipo, valor_actual, mejor_valor)
        )

    while True:
        if es_objetivo(estado):
            agregar([], None, "fin")
            condicion = "objetivo alcanzado"
            break
        if iteraciones >= parametros.max_iteraciones:
            agregar([], None, "fin")
            condicion = "límite de iteraciones"
            break

        vecinos = vecinos_de(estado)
        iteraciones += 1
        evaluaciones += len(vecinos)
        elegido: tuple[object, float] | None = None
        for destino, valor in vecinos:  # el primero gana los empates
            if elegido is None or es_mejor(valor, elegido[1]):
                elegido = (destino, valor)

        tipo = None
        if elegido is not None:
            if valor_actual is None:
                tipo = "movimiento inicial"
            elif es_mejor(elegido[1], valor_actual):
                tipo = "mejora"
            elif (
                elegido[1] == valor_actual
                and parametros.laterales
                and laterales_seguidos < parametros.max_laterales
            ):
                tipo = "lateral"

        if elegido is not None and tipo is not None:
            destino, valor = elegido
            if mejor_valor is None or es_mejor(valor, mejor_valor):
                mejor_valor, mejor_estado, corrida_del_mejor = valor, destino, reinicios
            agregar(vecinos, destino, tipo)  # la fila ya muestra el mejor valor tras el movimiento
            laterales_seguidos = laterales_seguidos + 1 if tipo == "lateral" else 0
            estado, valor_actual = destino, valor
            trayectorias[-1].append(estado)
            orden.append(estado)
            continue

        # Óptimo local: no hay mejora ni lateral posible.
        agregar(vecinos, None, "óptimo local")
        en_meseta = (
            elegido is not None
            and elegido[1] == valor_actual
            and parametros.laterales
            and parametros.max_laterales > 0
        )
        quedan_reinicios = reinicios < parametros.max_reinicios
        candidatos = candidatos_de_reinicio(estado) if quedan_reinicios else []
        if quedan_reinicios and not candidatos:
            notas.append("No hay otro estado al cual reiniciar: el algoritmo termina en este óptimo local.")
        if candidatos:
            estado = rng.choice(candidatos)
            reinicios += 1
            laterales_seguidos = 0
            valor_actual = valor_inicial(estado)
            if valor_actual is not None:
                evaluaciones += 1
                if mejor_valor is None or es_mejor(valor_actual, mejor_valor):
                    mejor_valor, mejor_estado, corrida_del_mejor = valor_actual, estado, reinicios
            trayectorias.append([estado])
            orden.append(estado)
            agregar([], None, "reinicio")
            continue
        if parametros.max_reinicios > 0 and reinicios >= parametros.max_reinicios:
            condicion = "reinicios agotados"
        elif en_meseta:
            condicion = "meseta (laterales agotados)"
        else:
            condicion = "óptimo local sin reinicios disponibles"
        break

    if mejor_valor is not None and optimo_global is not None and es_mejor(optimo_global, mejor_valor):
        notas.append(
            f"El mejor valor encontrado ({formatear_numero(mejor_valor)}) no alcanza el mejor valor "
            f"posible del problema ({formatear_numero(optimo_global)}): Hill Climbing solo mira a "
            "los vecinos y puede quedarse en un óptimo local."
        )
    return ResultadoHC(
        modo=parametros.modo,
        filas=filas,
        orden_visita=orden,
        ruta=list(trayectorias[corrida_del_mejor]),
        mejor_estado=mejor_estado,
        mejor_valor=mejor_valor,
        reinicios=reinicios,
        iteraciones=iteraciones,
        evaluaciones=evaluaciones,
        tiempo_s=max(time.perf_counter() - reloj, _MIN_TIEMPO_S),
        condicion_terminacion=condicion,
        objetivo_alcanzado=(condicion == "objetivo alcanzado") if con_objetivo else None,
        optimo_global=optimo_global,
        semilla=parametros.semilla,
        notas=notas,
    )


# ---------------------------------------------------------------------------
# Fachadas
# ---------------------------------------------------------------------------

def ejecutar_hc_grafo(
    problema: ProblemaGrafo,
    inicio: str,
    objetivo: str | None = None,
    parametros: ParametrosHC | None = None,
) -> ResultadoHC:
    """Hill Climbing sobre un grafo: cada arista A→B es un movimiento que vale lo que dice su
    número. Con ``objetivo`` termina al llegar a él. Lanza ``ValueError`` (en español) si el
    inicio o el objetivo no son nodos del grafo o si los parámetros no son válidos."""
    parametros = parametros if parametros is not None else ParametrosHC()
    _validar_parametros(parametros)
    if not isinstance(problema, ProblemaGrafo) or not problema.adyacencia:
        raise ValueError("El grafo no tiene ningún nodo.")
    adyacencia = problema.adyacencia
    if not isinstance(inicio, str) or inicio not in adyacencia:
        raise ValueError(f'El nodo inicial "{inicio}" no existe en el grafo.')
    if objetivo is not None and (not isinstance(objetivo, str) or objetivo not in adyacencia):
        raise ValueError(f'El nodo objetivo "{objetivo}" no existe en el grafo.')

    nodos = list(adyacencia)
    costos = [costo for destinos in adyacencia.values() for costo in destinos.values()]
    mejor_posible = (max if parametros.modo == "max" else min)(costos) if costos else None
    notas = [
        "En un grafo cada movimiento A→B vale el número de su arista (no se acumula como costo "
        "del camino).",
    ]
    return _ascender(
        parametros=parametros,
        inicio=inicio,
        vecinos_de=lambda nodo: [(vecino, float(costo)) for vecino, costo in adyacencia[nodo].items()],
        valor_inicial=lambda nodo: None,
        candidatos_de_reinicio=lambda nodo: [otro for otro in nodos if otro != nodo],
        es_objetivo=lambda nodo: nodo == objetivo,
        con_objetivo=objetivo is not None,
        optimo_global=None if mejor_posible is None else float(mejor_posible),
        notas=notas,
    )


def _estado_del_dominio(problema: ProblemaPaisaje, inicio: object) -> float:
    """El estado del dominio que es ``inicio``; ``ValueError`` si no es uno de ellos."""
    if isinstance(inicio, bool) or not isinstance(inicio, (int, float)) or not math.isfinite(inicio):
        raise ValueError(f"El estado inicial {inicio!r} no es un número del dominio.")
    estados = problema.estados
    posicion = round((inicio - problema.dominio_min) / problema.paso)
    if not 0 <= posicion < len(estados) or not math.isclose(
        estados[posicion], inicio, rel_tol=0.0, abs_tol=problema.paso * 1e-6
    ):
        raise ValueError(
            f"El estado inicial {formatear_numero(float(inicio))} no pertenece al dominio "
            f"(de {formatear_numero(problema.dominio_min)} a {formatear_numero(problema.dominio_max)}, "
            f"paso {formatear_numero(problema.paso)})."
        )
    return estados[posicion]


def ejecutar_hc_paisaje(
    problema: ProblemaPaisaje,
    inicio: float | None = None,
    parametros: ParametrosHC | None = None,
) -> ResultadoHC:
    """Hill Climbing sobre un paisaje discreto: los vecinos de ``x`` son ``x ± paso`` y un
    movimiento vale el valor de la función en el vecino. Con ``inicio=None`` el estado
    inicial es aleatorio (según la semilla). Lanza ``ValueError`` (en español) si el inicio no
    es un estado del dominio o si los parámetros no son válidos."""
    parametros = parametros if parametros is not None else ParametrosHC()
    _validar_parametros(parametros)
    if not isinstance(problema, ProblemaPaisaje) or problema.n == 0:
        raise ValueError("El paisaje no tiene ningún estado.")
    estados = problema.estados
    valores = problema.valores
    posicion = {x: i for i, x in enumerate(estados)}
    notas = [
        "En el paisaje los vecinos de x son x ± paso y cada movimiento vale el valor de la "
        "función en el vecino.",
    ]
    if inicio is None:
        primero = estados[random.Random(f"inicio-{parametros.semilla}").randrange(len(estados))]
        notas.append(
            f"Estado inicial aleatorio (semilla {parametros.semilla}): x = {formatear_numero(primero)}."
        )
    else:
        primero = _estado_del_dominio(problema, inicio)

    def vecinos_de(x: float) -> list[tuple[float, float]]:
        i = posicion[x]
        return [(estados[j], valores[j]) for j in (i - 1, i + 1) if 0 <= j < len(estados)]

    return _ascender(
        parametros=parametros,
        inicio=primero,
        vecinos_de=vecinos_de,
        valor_inicial=lambda x: valores[posicion[x]],
        candidatos_de_reinicio=lambda x: [otro for otro in estados if otro != x],
        es_objetivo=lambda x: False,
        con_objetivo=False,
        optimo_global=float((max if parametros.modo == "max" else min)(valores)),
        notas=notas,
    )


# ---------------------------------------------------------------------------
# Tabla
# ---------------------------------------------------------------------------

def _texto_de_estado(estado: object) -> str:
    return formatear_numero(float(estado)) if isinstance(estado, float) else str(estado)


def _texto_de_valor(valor: float | None) -> str:
    return _SIN_DATO if valor is None else formatear_numero(valor)


def tabla_hc(resultado: ResultadoHC) -> pd.DataFrame:
    """La tabla de seguimiento del manual §8.2: una fila por paso, todo en texto salvo
    ``Paso`` y ``Reinicio`` (así Streamlit puede convertirla sin columnas mezcladas)."""
    filas = []
    for fila in resultado.filas:
        estado = _texto_de_estado(fila.estado)
        vecinos = ", ".join(
            f"{_texto_de_estado(vecino)} ({formatear_numero(valor)})"
            for vecino, valor in fila.vecinos_evaluados
        )
        filas.append(
            {
                "Paso": fila.paso,
                "Reinicio": fila.reinicio,
                "Estado": estado,
                "Vecinos evaluados": vecinos or _SIN_DATO,
                "Movimiento elegido": (
                    _SIN_DATO if fila.movimiento is None else f"{estado} → {_texto_de_estado(fila.movimiento)}"
                ),
                "Tipo de movimiento": fila.tipo,
                "Valor actual": _texto_de_valor(fila.valor_actual),
                "Mejor valor conocido": _texto_de_valor(fila.mejor_valor),
            }
        )
    return pd.DataFrame(filas, columns=COLUMNAS_HC)
