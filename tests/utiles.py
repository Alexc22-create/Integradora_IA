"""Ayudas comunes de las pruebas de los algoritmos de búsqueda y de optimización."""
import random
import signal
from contextlib import contextmanager
from typing import Literal

from integradora.busqueda.espacio import EspacioBusqueda, Estado, crear_espacio
from integradora.busqueda.resultado import ResultadoBusqueda
from integradora.datos.cargador import cargar_ejemplo, listar_ejemplos
from integradora.datos.modelos import (
    Heuristica,
    ParametrosGA,
    Problema,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    Variable,
)

# Texto de las notas de Greedy y A* sobre la h de los nodos que no la declaran.
PREFIJO_SIN_H = "Sin h declarada (se trata como infinita): "


def nota_objetivo_sin_h(objetivo: str) -> str:
    """La nota de un objetivo sin h declarada: su h se toma como 0, no como infinita."""
    return f"El objetivo {objetivo} no tiene h declarada: se toma h = 0"


def con_tope(monkeypatch, tope: int) -> None:
    """Pone en ``tope`` el máximo de pasos registrados (los algoritmos lo leen al usarlo)."""
    monkeypatch.setattr("integradora.busqueda.resultado.MAX_PASOS_REGISTRADOS", tope)


def nota_del_tope(tope: int, expansiones: int) -> str:
    """La nota que avisa de que solo se registraron ``tope`` pasos de ``expansiones``."""
    return (
        f"Solo se registraron los primeros {tope} pasos de {expansiones}; "
        "el algoritmo corrió completo."
    )


def objetivos_validos(problema: Problema) -> list:
    """Sin objetivo (``None``) y cada estado del problema; una optimización solo tiene ``None``."""
    try:
        estados = crear_espacio(problema).estados()
    except TypeError:  # una optimización no tiene estados
        estados = []
    return [None, *estados]


def espacio_de_ejemplo(ejemplo: str) -> EspacioBusqueda:
    """Espacio de búsqueda del archivo ``ejemplos_json/<ejemplo>``."""
    return crear_espacio(cargar_ejemplo(ejemplo).problema)


def ejemplos_validos() -> list[str]:
    """Los archivos de ``ejemplos_json/`` que cargan bien (los ``invalido_*`` fallan a propósito)."""
    return [nombre for nombre in listar_ejemplos() if cargar_ejemplo(nombre).ok]


# Los archivos de ``ejemplos_json/`` que son un grafo, un árbol o un laberinto (no la optimización).
EJEMPLOS_DE_BUSQUEDA = [
    nombre
    for nombre in listar_ejemplos()
    if isinstance(cargar_ejemplo(nombre).problema, (ProblemaGrafo, ProblemaLaberinto))
]


def extremos_validos(problema: ProblemaGrafo | ProblemaLaberinto) -> tuple[Estado, Estado]:
    """Inicio y objetivo válidos: los del archivo o, si faltan o no existen, el primer y último estado."""
    estados = crear_espacio(problema).estados()
    inicio = problema.inicio if problema.inicio in estados else estados[0]
    objetivo = problema.objetivo if problema.objetivo in estados else estados[-1]
    return inicio, objetivo


def resultado_busqueda(
    algoritmo: str,
    ruta: list[Estado] | None = None,
    costo: float | None = None,
    *,
    expansiones: int = 1,
    generados: int = 1,
    tiempo_s: float | None = None,
    notas: list[str] | None = None,
) -> ResultadoBusqueda:
    """``ResultadoBusqueda`` escrito a mano; sin ``ruta`` es una búsqueda que no encontró nada.

    Sirve para probar la tabla y la explicación con números controlados, sin correr
    ningún algoritmo. No rellena ``pasos`` ni ``orden_expansion``.
    """
    return ResultadoBusqueda(
        algoritmo=algoritmo,
        encontrada=ruta is not None,
        ruta=ruta,
        costo=costo,
        orden_expansion=[],
        pasos=[],
        expansiones=expansiones,
        generados=generados,
        tiempo_s=tiempo_s,
        notas=list(notas or []),
    )


def espacio_grafo(adyacencia: dict[str, list[str]]) -> EspacioBusqueda:
    """Espacio de un grafo dirigido sin costos ni heurística, a partir de listas de vecinos."""
    problema = ProblemaGrafo(
        adyacencia={
            nodo: {vecino: 1.0 for vecino in vecinos} for nodo, vecinos in adyacencia.items()
        },
        dirigido=True,
        ponderado=False,
        tipo="grafo",
    )
    return crear_espacio(problema)


def espacio_grafo_con_costos(adyacencia: dict[str, dict[str, float]]) -> EspacioBusqueda:
    """Espacio de un grafo dirigido con costos, a partir de ``{origen: {destino: costo}}``.

    No valida los costos: sirve también para construir a propósito costos negativos.
    """
    problema = ProblemaGrafo(
        adyacencia={
            origen: {destino: float(costo) for destino, costo in destinos.items()}
            for origen, destinos in adyacencia.items()
        },
        dirigido=True,
        ponderado=True,
        tipo="grafo",
    )
    return crear_espacio(problema)


def espacio_laberinto(matriz: list[list[int]]) -> EspacioBusqueda:
    """Espacio de un laberinto a partir de su matriz (0 libre, 1 pared)."""
    return crear_espacio(ProblemaLaberinto(matriz=matriz))


def problema_grafo(
    adyacencia: dict[str, list[str] | dict[str, float]],
    *,
    dirigido: bool = True,
    heuristica: Heuristica | None = None,
    tipo: Literal["arbol", "grafo"] = "grafo",
) -> ProblemaGrafo:
    """Problema de un grafo con costos, a partir de ``adyacencia`` y, si se da, su ``heuristica``.

    ``adyacencia`` da, por nodo, un diccionario ``{destino: costo}`` o una lista de
    destinos (costo 1). No valida nada: sirve también para construir a propósito costos
    negativos o una heurística incompleta. Con ``dirigido=False`` solo cambia la bandera
    del problema; la adyacencia se usa tal cual, así que las aristas de ida y vuelta hay
    que darlas completas.
    """
    return ProblemaGrafo(
        adyacencia={origen: _con_costos(destinos) for origen, destinos in adyacencia.items()},
        dirigido=dirigido,
        ponderado=True,
        tipo=tipo,
        heuristica=heuristica,
    )


def espacio_grafo_con_heuristica(
    adyacencia: dict[str, list[str] | dict[str, float]],
    objetivo: str,
    valores: dict[str, float],
    *,
    dirigido: bool = True,
) -> EspacioBusqueda:
    """Espacio de un grafo con la heurística ``valores`` hacia ``objetivo``.

    ``valores`` puede omitir nodos: un nodo sin valor no tiene h declarada. El resto
    (``adyacencia``, ``dirigido``, sin validar) es como en ``problema_grafo``.
    """
    heuristica = Heuristica(
        objetivo=objetivo, valores={nodo: float(valor) for nodo, valor in valores.items()}
    )
    return crear_espacio(problema_grafo(adyacencia, dirigido=dirigido, heuristica=heuristica))


def adyacencia_aleatoria(
    semilla: int, n_nodos: int, n_aristas: int, *, dirigido: bool = True
) -> dict[str, dict[str, float]]:
    """Grafo de nodos ``N0``, ``N1``... con ``n_aristas`` aristas distintas, sin lazos.

    Los costos son enteros de 0 a 9 (como ``float``). Con ``dirigido=False`` cada arista
    se guarda en los dos sentidos con el mismo costo, y ``n_aristas`` cuenta aristas, no
    entradas. Lanza ``ValueError`` si no caben tantas aristas.
    """
    maximo = n_nodos * (n_nodos - 1) // (1 if dirigido else 2)
    if n_aristas > maximo:
        raise ValueError(f"{n_nodos} nodos admiten a lo sumo {maximo} aristas, no {n_aristas}.")
    azar = random.Random(semilla)
    adyacencia: dict[str, dict[str, float]] = {f"N{i}": {} for i in range(n_nodos)}
    nodos = list(adyacencia)
    aristas = 0
    while aristas < n_aristas:
        origen, destino = azar.sample(nodos, 2)
        if destino in adyacencia[origen] or (not dirigido and origen in adyacencia[destino]):
            continue
        costo = float(azar.randint(0, 9))
        adyacencia[origen][destino] = costo
        if not dirigido:
            adyacencia[destino][origen] = costo
        aristas += 1
    return adyacencia


def _con_costos(destinos: list[str] | dict[str, float]) -> dict[str, float]:
    """``{destino: costo}`` a partir de ese mismo diccionario o de una lista (costo 1)."""
    if isinstance(destinos, dict):
        return {destino: float(costo) for destino, costo in destinos.items()}
    return {destino: 1.0 for destino in destinos}


@contextmanager
def con_limite(segundos: float):
    """Falla si el bloque tarda más de ``segundos`` (un algoritmo colgado no detiene la suite).

    Usa una señal POSIX; donde no existe (Windows) no pone límite y el bloque corre igual.
    """
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _agotado(numero, marco):
        raise TimeoutError(f"el bloque tardó más de {segundos} s: ¿se colgó?")

    anterior = signal.signal(signal.SIGALRM, _agotado)
    signal.setitimer(signal.ITIMER_REAL, segundos)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, anterior)


def problema_optimizacion(
    funcion: str,
    variables: dict[str, tuple[float, float] | tuple[float, float, str]],
    *,
    objetivo: Literal["max", "min"] = "max",
    restricciones: list[str] | None = None,
    **parametros: int | float,
) -> ProblemaOptimizacion:
    """Problema de optimización a partir de ``{nombre: (min, max)}`` o ``(min, max, tipo)``.

    Los ``parametros`` (``poblacion``, ``generaciones``...) sustituyen a los valores por
    defecto de ``ParametrosGA``. No valida nada: sirve para construir casos degenerados.
    """
    return ProblemaOptimizacion(
        objetivo=objetivo,
        funcion=funcion,
        variables={nombre: Variable(*limites) for nombre, limites in variables.items()},
        restricciones=list(restricciones or []),
        parametros=ParametrosGA(**parametros),
    )
