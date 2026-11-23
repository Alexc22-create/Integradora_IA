"""Explicación en español de una comparativa, escrita con plantillas y sin LLM (diseño §9).

Es determinista y funciona sin internet: el mismo conjunto de resultados da siempre el
mismo texto. Se compone de hasta tres párrafos, separados por una línea en blanco:

1. UCS y A*, que son los que pueden certificar el costo óptimo;
2. los demás algoritmos (BFS, DFS, Greedy...) comparados con el mejor costo, y los que no
   encontraron ruta;
3. si se da la inferencia del sistema experto, lo que recomendó y las reglas que lo
   respaldan.

Lo que el texto afirma:

- "El óptimo" solo se nombra cuando está certificado: UCS encontró una ruta (con costos no
  negativos garantiza el menor costo), o A* encontró una ruta y la inferencia dice que su
  heurística es admisible. Si no, la referencia es "el menor costo encontrado" y no se
  promete nada más. Si algún resultado supera al supuesto óptimo, la certificación se
  retira: un resultado que la contradice prueba que no valía (p. ej. costos negativos).
- BFS minimiza el número de pasos, no el costo. DFS y Greedy no garantizan nada. Si A* queda
  peor que UCS, su heurística no es admisible, y el texto lo dice.
- "No existe ruta" solo se dice si algún algoritmo agotó la búsqueda (``NOTA_SIN_RUTA``); si
  ninguno encontró ruta por otra causa (un costo negativo, por ejemplo), el texto remite a
  las notas de cada algoritmo.

Los números se escriben con ``formatear_numero`` (``9.0`` -> ``9``). El texto no usa marcas de
markdown: son frases y párrafos.
"""
import math
from dataclasses import dataclass

from integradora.busqueda.resultado import NOTA_SIN_RUTA, ResultadoBusqueda, formatear_numero
from integradora.experto.motor import ResultadoInferencia
from integradora.experto.reglas import REGLAS

SIN_ALGORITMOS = "No se ejecutó ningún algoritmo."
SIN_RECOMENDACION = "El sistema experto no recomendó ningún algoritmo para esta meta y prioridad."

_UCS = "UCS"
_ASTAR = "A*"
# Pública: la interfaz también la usa para saber qué algoritmos recomienda cada regla de la traza.
REGLAS_POR_ID = {regla.id: regla for regla in REGLAS}


def explicar(
    resultados: list[ResultadoBusqueda], inferencia: ResultadoInferencia | None = None
) -> str:
    """Explica en español qué muestra la comparativa; con ``inferencia``, añade las reglas.

    ``resultados`` son los de ``ejecutar_comparativa``. No lanza excepciones por ningún
    conjunto de resultados con la forma que producen los algoritmos: sin resultados, con uno
    solo o con algunos (o todos) sin ruta, devuelve un texto que lo dice.
    """
    if not resultados:
        return SIN_ALGORITMOS
    parrafos = _parrafos_de_resultados(resultados, inferencia)
    if inferencia is not None:
        parrafos.append(_parrafo_de_reglas(resultados, inferencia))
    return "\n\n".join(parrafos)


# ---------------------------------------------------------------------------
# Los resultados
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Referencia:
    """El costo con el que se compara a todos: el óptimo, si está certificado, o el menor."""

    valor: float
    certificada: bool

    @property
    def nombre(self) -> str:
        return "el óptimo" if self.certificada else "el menor costo encontrado"

    @property
    def con_costo(self) -> str:
        return f"{self.nombre} ({formatear_numero(self.valor)})"


def _parrafos_de_resultados(
    resultados: list[ResultadoBusqueda], inferencia: ResultadoInferencia | None
) -> list[str]:
    encontrados = [res for res in resultados if res.encontrada]
    sin_ruta = [res for res in resultados if not res.encontrada]
    if not encontrados:
        return [_ninguno_encontro_ruta(sin_ruta)]

    referencia = _referencia(encontrados, inferencia)
    optimos = [res for res in encontrados if res.algoritmo in (_UCS, _ASTAR)]
    otros = [res for res in encontrados if res.algoritmo not in (_UCS, _ASTAR)]
    # Con un solo resultado no hay con qué compararlo, y la referencia es él mismo.
    solo = len(encontrados) == 1

    primero = _frases_de_ucs_y_astar(optimos, referencia, inferencia)
    segundo = [_frase_de_otro(res, referencia, solo) for res in otros]
    if sin_ruta:
        verbo = "no encontró" if len(sin_ruta) == 1 else "no encontraron"
        nombres = _unir([res.algoritmo for res in sin_ruta])
        segundo.append(f"{nombres} {verbo} ruta (ver sus notas).")
    return [" ".join(frases) for frases in (primero, segundo) if frases]


def _referencia(
    encontrados: list[ResultadoBusqueda], inferencia: ResultadoInferencia | None
) -> _Referencia:
    optimo = _costo_optimo(encontrados, inferencia)
    if optimo is not None:
        return _Referencia(optimo, certificada=True)
    return _Referencia(min(res.costo for res in encontrados), certificada=False)


def _costo_optimo(
    encontrados: list[ResultadoBusqueda], inferencia: ResultadoInferencia | None
) -> float | None:
    """El costo óptimo si algún resultado lo certifica; si no, ``None``."""
    hechos = inferencia.hechos if inferencia is not None else {}
    if hechos.get("costos_no_negativos") is False:
        return None  # UCS y A* solo garantizan el óptimo con costos no negativos
    ucs = _buscar(encontrados, _UCS)
    astar = _buscar(encontrados, _ASTAR)
    if ucs is not None:
        candidato = ucs.costo
    elif astar is not None and hechos.get("heuristica_admisible") is True:
        candidato = astar.costo
    else:
        return None
    if any(res.costo < candidato and not _iguales(res.costo, candidato) for res in encontrados):
        return None  # algo lo supera: no era el óptimo
    return candidato


def _frases_de_ucs_y_astar(
    optimos: list[ResultadoBusqueda],
    referencia: _Referencia,
    inferencia: ResultadoInferencia | None,
) -> list[str]:
    ucs = _buscar(optimos, _UCS)
    astar = _buscar(optimos, _ASTAR)
    if ucs is not None and astar is not None:
        return _frases_del_par(ucs, astar, referencia)
    if ucs is not None:
        nodos, costo = _nodos(ucs.expansiones), formatear_numero(ucs.costo)
        if referencia.certificada:
            return [f"UCS expandió {nodos} y encontró el costo óptimo ({costo})."]
        return [f"UCS expandió {nodos} y encontró un costo de {costo}."]
    if astar is not None:
        nodos, costo = _nodos(astar.expansiones), formatear_numero(astar.costo)
        if referencia.certificada:
            return [
                f"A* expandió {nodos} y encontró el costo óptimo ({costo}): "
                "su heurística es admisible."
            ]
        hechos = inferencia.hechos if inferencia is not None else {}
        causa = (
            "su heurística no es admisible"
            if hechos.get("heuristica_admisible") is False
            else "no se verificó que su heurística sea admisible"
        )
        return [
            f"A* expandió {nodos} y encontró un costo de {costo}, "
            f"sin garantía de que sea el menor: {causa}."
        ]
    return []


def _frases_del_par(
    ucs: ResultadoBusqueda, astar: ResultadoBusqueda, referencia: _Referencia
) -> list[str]:
    """UCS y A* juntos: cuántos nodos expandió cada uno y si llegaron al mismo costo."""
    if astar.expansiones == ucs.expansiones:
        apertura = f"A* y UCS expandieron {_nodos(ucs.expansiones)} cada uno"
    else:
        apertura = f"A* expandió {_nodos(astar.expansiones)} y UCS expandió {ucs.expansiones}"
    costo_ucs = formatear_numero(ucs.costo)
    if _iguales(astar.costo, ucs.costo):
        frases = [f"{apertura}, con el mismo costo ({costo_ucs})."]
        if referencia.certificada:
            frases.append(f"UCS garantiza que {costo_ucs} es el costo óptimo.")
        return frases
    costo_astar = formatear_numero(astar.costo)
    if referencia.certificada:  # UCS es el óptimo, así que A* quedó por encima
        return [
            f"{apertura}, pero A* encontró un costo mayor ({costo_astar}) que el óptimo de UCS "
            f"({costo_ucs}): su heurística sobreestima la distancia real en algún nodo "
            "(no es admisible) y por eso no garantiza el menor costo."
        ]
    return [f"{apertura}, pero con costos distintos: A* encontró {costo_astar} y UCS {costo_ucs}."]


def _frase_de_otro(res: ResultadoBusqueda, referencia: _Referencia, solo: bool) -> str:
    """La frase de un algoritmo que no es UCS ni A*, comparado con la referencia."""
    if solo:
        return _frase_sin_comparar(res)
    igual = _iguales(res.costo, referencia.valor)
    return _PLANTILLAS.get(res.algoritmo, _frase_generica)(res, igual, referencia)


def _frase_sin_comparar(res: ResultadoBusqueda) -> str:
    costo, pasos = formatear_numero(res.costo), len(res.ruta) - 1
    if res.algoritmo == "BFS":
        return (
            f"BFS minimiza el número de pasos ({pasos}) y encontró una ruta de costo {costo}; "
            "con un solo resultado no hay con qué comparar el costo."
        )
    return (
        f"{res.algoritmo} encontró una ruta de {_pasos(pasos)} y costo {costo}; "
        "con un solo resultado no hay con qué compararla."
    )


def _frase_bfs(res: ResultadoBusqueda, igual: bool, referencia: _Referencia) -> str:
    pasos = len(res.ruta) - 1
    costo = formatear_numero(res.costo)
    if igual:
        return (
            f"BFS minimiza el número de pasos ({pasos}) y su costo ({costo}) "
            f"es {referencia.nombre}."
        )
    return (
        f"BFS minimiza el número de pasos ({pasos}), pero su costo ({costo}) es mayor que "
        f"{referencia.con_costo}."
    )


def _frase_dfs(res: ResultadoBusqueda, igual: bool, referencia: _Referencia) -> str:
    costo = formatear_numero(res.costo)
    if igual:
        return (
            "DFS no garantiza ni pocos pasos ni bajo costo, aunque esta vez su costo "
            f"({costo}) es {referencia.nombre}."
        )
    return (
        f"DFS no garantiza ni pocos pasos ni bajo costo: su costo ({costo}) es mayor que "
        f"{referencia.con_costo}."
    )


def _frase_greedy(res: ResultadoBusqueda, igual: bool, referencia: _Referencia) -> str:
    nodos = _nodos(res.expansiones)
    costo = formatear_numero(res.costo)
    if igual:
        return (
            f"Greedy expandió {nodos} y su costo ({costo}) es {referencia.nombre}, "
            "aunque se guía solo por h(n) y no lo garantiza."
        )
    return (
        f"Greedy expandió {nodos}, pero su costo ({costo}) es mayor que "
        f"{referencia.con_costo}: se guía solo por h(n) y no garantiza el menor costo."
    )


def _frase_generica(res: ResultadoBusqueda, igual: bool, referencia: _Referencia) -> str:
    """Un algoritmo registrado después de escribir estas plantillas."""
    costo = formatear_numero(res.costo)
    if igual:
        return f"El costo de {res.algoritmo} ({costo}) es {referencia.nombre}."
    return f"El costo de {res.algoritmo} ({costo}) es mayor que {referencia.con_costo}."


_PLANTILLAS = {"BFS": _frase_bfs, "DFS": _frase_dfs, "Greedy": _frase_greedy}


def _ninguno_encontro_ruta(sin_ruta: list[ResultadoBusqueda]) -> str:
    """Nadie encontró ruta: solo se dice que no existe si alguno agotó la búsqueda."""
    sujeto = (
        f"{sin_ruta[0].algoritmo} no encontró ruta"
        if len(sin_ruta) == 1
        else "Ningún algoritmo encontró ruta"
    )
    if any(NOTA_SIN_RUTA in res.notas for res in sin_ruta):
        return f"{sujeto}: no existe ruta del inicio al objetivo."
    return f"{sujeto}, pero eso no prueba que no exista: revisa sus notas para ver la causa."


# ---------------------------------------------------------------------------
# Las reglas del sistema experto
# ---------------------------------------------------------------------------

def _parrafo_de_reglas(
    resultados: list[ResultadoBusqueda], inferencia: ResultadoInferencia
) -> str:
    """Lo que recomendó el sistema experto, las reglas que lo respaldan y sus advertencias."""
    recomendados = inferencia.recomendados
    if recomendados:
        frases = [f"El sistema experto recomendó {_unir(recomendados)}."]
    else:
        frases = [SIN_RECOMENDACION]

    razones_citadas = set()
    for traza in inferencia.traza:
        regla = REGLAS_POR_ID.get(traza.regla_id)
        if regla is not None and set(regla.efecto.recomendados) & set(recomendados):
            frases.append(f"{traza.regla_id}: {traza.razon}")
            razones_citadas.add(traza.razon)

    # Solo las advertencias de los algoritmos que se compararon, sin repetir una razón que
    # ya se citó con su regla ni la que comparten dos algoritmos (p. ej. BFS y DFS en R15).
    comparados = {res.algoritmo for res in resultados}
    advertencias = dict.fromkeys(
        razon
        for algoritmo, razones in inferencia.advertencias.items()
        if algoritmo in comparados
        for razon in razones
        if razon not in razones_citadas
    )
    frases.extend(f"Advertencia: {razon}" for razon in advertencias)
    return " ".join(frases)


# ---------------------------------------------------------------------------
# Ayudas de redacción
# ---------------------------------------------------------------------------

def _buscar(resultados: list[ResultadoBusqueda], algoritmo: str) -> ResultadoBusqueda | None:
    return next((res for res in resultados if res.algoritmo == algoritmo), None)


def _iguales(a: float, b: float) -> bool:
    """Mismo costo, sin que el ruido de la coma flotante (0.1 + 0.2) lo desmienta."""
    return math.isclose(a, b, rel_tol=1e-9)


def _nodos(cantidad: int) -> str:
    return f"{cantidad} nodo" if cantidad == 1 else f"{cantidad} nodos"


def _pasos(cantidad: int) -> str:
    return f"{cantidad} paso" if cantidad == 1 else f"{cantidad} pasos"


def _unir(nombres: list[str]) -> str:
    """``A``, ``A y B``, ``A, B y C``."""
    if len(nombres) < 2:
        return "".join(nombres)
    return f"{', '.join(nombres[:-1])} y {nombres[-1]}"
