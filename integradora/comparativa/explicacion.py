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

Además de ``explicar``, ``conclusion_automatica`` cierra una comparativa en cinco partes (el
criterio, los resultados, el favorecido, la justificación y las limitaciones) y distingue una
ruta **válida** (llega al objetivo) de una **óptima demostrada** (hay una garantía que lo
prueba): UCS la tiene con costos no negativos, BFS con costo uniforme y A* solo con una
heurística admisible; Greedy y DFS nunca.
"""
import math
from dataclasses import dataclass
from typing import Sequence

from integradora.busqueda import ALGORITMOS
from integradora.busqueda.resultado import NOTA_SIN_RUTA, ResultadoBusqueda, formatear_numero
from integradora.comparativa.tabla import Condicion, comparables
from integradora.experto.experimentos import Experimento
from integradora.experto.hechos import Hechos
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


# ---------------------------------------------------------------------------
# La conclusión automática
# ---------------------------------------------------------------------------

CRITERIOS = ("pasos", "costo", "expansiones", "tiempo")
# Dos tiempos que difieren menos de esto (en proporción del menor) son ruido de la medición.
TOLERANCIA_DE_TIEMPO = 0.05

_ETIQUETAS = {
    "pasos": "Menos pasos (aristas de la ruta)",
    "costo": "Menor costo de la ruta",
    "expansiones": "Menos nodos expandidos (esfuerzo de la búsqueda)",
    "tiempo": "Menor tiempo de ejecución (mediana de varias corridas)",
}
# Lo que se dice del ganador y del empate de cada criterio.
_MENOR = {
    "pasos": "el menor número de pasos",
    "costo": "el menor costo",
    "expansiones": "el menor número de expansiones",
    "tiempo": "el menor tiempo",
}
_EMPATE_EN = {"pasos": "pasos", "costo": "costo", "expansiones": "expansiones", "tiempo": "tiempo"}
_VALIDA = "ruta válida, sin garantía de ser óptima"


@dataclass(frozen=True)
class ConclusionAutomatica:
    """La conclusión de una comparativa, en las cinco partes en que se lee.

    ``criterio`` es lo que se compara; ``resultados``, el valor de cada algoritmo;
    ``favorecido``, quién gana (o que no hay ganador único o ninguno); ``justificacion``, por
    qué y si su ruta es solo válida u óptima demostrada; ``limitaciones``, lo que esta
    comparación no permite afirmar. Todas son frases en español.
    """

    criterio: str
    resultados: str
    favorecido: str
    justificacion: str
    limitaciones: str

    def como_texto(self) -> str:
        """Las cinco partes, una por línea y con su encabezado."""
        return "\n".join(
            (
                f"Criterio: {self.criterio}",
                f"Resultados: {self.resultados}",
                f"Favorecido: {self.favorecido}",
                f"Justificación: {self.justificacion}",
                f"Limitaciones: {self.limitaciones}",
            )
        )


def conclusion_automatica(
    resultados: Sequence[ResultadoBusqueda],
    criterio: str,
    *,
    experimento: Experimento | None = None,
    condiciones: Sequence[Condicion] = (),
    hechos: Hechos | None = None,
) -> ConclusionAutomatica:
    """Quién gana la comparativa según ``criterio`` (``pasos``, ``costo``, ``expansiones`` o ``tiempo``).

    Solo compiten los algoritmos que encontraron ruta (y, en el tiempo, los que lo tienen
    medido): uno que falla no gana por rápido. Reconoce el empate (en el tiempo, una
    diferencia menor al 5 % lo es) y la ausencia de ganador, y no compara resultados que
    ``comparables`` rechaza. Que la ruta del favorecido sea óptima solo se afirma si hay una
    garantía: ``hechos`` son los del sistema experto (``ponderado``, ``costos_no_negativos``
    y ``heuristica_admisible``; sin ellos A* y BFS no se dan por óptimos). ``experimento``
    añade a las limitaciones qué pedía y si se cumplió, y ``condiciones`` las que no son
    iguales para todos los algoritmos. Lanza ``ValueError`` si ``criterio`` no es uno de los cuatro.
    """
    if criterio not in CRITERIOS:
        raise ValueError(f"criterio debe ser uno de: {', '.join(CRITERIOS)}; no {criterio!r}.")
    hechos = hechos or {}
    etiqueta = _ETIQUETAS[criterio]
    if not resultados:
        return ConclusionAutomatica(
            etiqueta, SIN_ALGORITMOS, "Ninguno: no hay resultados.",
            "No hay resultados que comparar.", "Sin resultados no hay nada que concluir.",
        )

    sin_medir = [res for res in resultados if criterio == "tiempo" and res.encontrada and res.tiempo_s is None]
    evaluables = [res for res in resultados if res not in sin_medir]
    limitaciones = _limitaciones_de_medicion(criterio, sin_medir)
    if not evaluables:
        return ConclusionAutomatica(
            etiqueta, _frase_de_resultados(resultados, criterio),
            "Ninguno: ningún resultado tiene el tiempo medido.",
            "Sin tiempo medido no se puede comparar el tiempo.",
            " ".join([*limitaciones, _INSTANCIA]),
        )

    ok, motivos = comparables(evaluables, criterio)
    if not ok:
        return ConclusionAutomatica(
            etiqueta, _frase_de_resultados(evaluables, criterio),
            "Ninguno: los resultados no se pueden comparar.",
            " ".join(motivos),
            " ".join([*limitaciones, "Hay que repetir la comparativa sobre el mismo problema.", _INSTANCIA]),
        )

    candidatos = [res for res in evaluables if res.encontrada]
    if not candidatos:
        sin_ruta = [res for res in evaluables if not res.encontrada]
        return ConclusionAutomatica(
            etiqueta, _frase_de_resultados(evaluables, criterio),
            "Ninguno: ningún algoritmo encontró ruta.",
            _ninguno_encontro_ruta(sin_ruta),
            " ".join([*limitaciones, _INSTANCIA]),
        )

    valores = {res.algoritmo: _valor(res, criterio) for res in candidatos}
    minimo = min(valores.values())
    ganadores = [res for res in candidatos if _empata(valores[res.algoritmo], minimo, criterio)]
    nombres = [res.algoritmo for res in ganadores]

    if len(resultados) == 1:
        favorecido = f"Sin comparación: solo se ejecutó {nombres[0]}"
        comparacion = "Con un solo algoritmo no hay con qué comparar."
    elif len(ganadores) > 1:
        favorecido = f"Sin ganador único: {_unir(nombres)} empatan ({_texto_de_valor(minimo, criterio)})"
        comparacion = _frase_de_empate(nombres, minimo, criterio)
    else:
        favorecido = nombres[0]
        comparacion = _frase_de_ganador(ganadores[0], candidatos, valores, criterio)

    garantias = [
        _garantia(res, "pasos" if criterio == "pasos" else "costo", hechos) for res in ganadores
    ]
    justificacion = [comparacion]
    if criterio in ("expansiones", "tiempo"):
        justificacion.append("Este criterio no mide la calidad de la ruta, solo el esfuerzo.")
    justificacion.extend(
        f"{res.algoritmo}: ruta óptima demostrada en {garantia.sobre} ({garantia.motivo})."
        if garantia.demostrada
        else f"{res.algoritmo}: {_VALIDA} ({garantia.motivo})."
        for res, garantia in zip(ganadores, garantias)
    )

    limitaciones += _limitaciones_de_la_comparacion(candidatos, ganadores, criterio, hechos)
    if experimento is not None and experimento.principal in ALGORITMOS:
        limitaciones.append(_frase_del_experimento(experimento, resultados, nombres))
    distintas = [c for c in condiciones if not c.compartida]
    if distintas:
        detalle = "; ".join(f"{c.nombre}: {c.valor}" for c in distintas)
        limitaciones.append(f"Condiciones que no son iguales para todos los algoritmos: {detalle}.")
    limitaciones.append(_INSTANCIA)
    return ConclusionAutomatica(
        etiqueta,
        _frase_de_resultados(evaluables, criterio),
        favorecido,
        " ".join(justificacion),
        " ".join(limitaciones),
    )


_INSTANCIA = "Es una sola instancia del problema: el resultado no se generaliza a otros."


def _valor(res: ResultadoBusqueda, criterio: str) -> float:
    """El valor que compite de un resultado con ruta (el tiempo, en milisegundos)."""
    if criterio == "pasos":
        return len(res.ruta) - 1
    if criterio == "costo":
        return res.costo
    if criterio == "expansiones":
        return res.expansiones
    return res.tiempo_s * 1000


def _empata(valor: float, minimo: float, criterio: str) -> bool:
    if criterio == "tiempo":
        return valor <= minimo * (1 + TOLERANCIA_DE_TIEMPO)
    return _iguales(valor, minimo)


def _texto_de_valor(valor: float, criterio: str) -> str:
    if criterio == "tiempo":
        return f"{_tiempo_en_ms(valor)} ms"
    texto = formatear_numero(valor)
    if criterio == "expansiones":
        return _nodos(int(valor))
    if criterio == "pasos":
        return _pasos(int(valor))
    return texto


def _tiempo_en_ms(milisegundos: float) -> str:
    """Tres cifras significativas (un tiempo medido no tiene más precisión que eso)."""
    return f"{milisegundos:.0f}" if milisegundos >= 1000 else f"{milisegundos:.3g}"


def _frase_de_resultados(resultados: Sequence[ResultadoBusqueda], criterio: str) -> str:
    """El valor de cada algoritmo que compite y los que no encontraron ruta."""
    partes = [
        f"{res.algoritmo}: {_texto_de_valor(_valor(res, criterio), criterio)}"
        for res in resultados
        if res.encontrada and (criterio != "tiempo" or res.tiempo_s is not None)
    ]
    partes += [f"{res.algoritmo} no encontró ruta" for res in resultados if not res.encontrada]
    return "; ".join(partes) or SIN_ALGORITMOS


def _frase_de_ganador(
    ganador: ResultadoBusqueda,
    candidatos: list[ResultadoBusqueda],
    valores: dict[str, float],
    criterio: str,
) -> str:
    otros = [res for res in candidatos if res is not ganador]
    propio = _texto_de_valor(valores[ganador.algoritmo], criterio)
    if not otros:
        medido = " y tiene el tiempo medido" if criterio == "tiempo" else ""
        return f"{ganador.algoritmo} es el único que encontró ruta{medido}."
    frente = _unir([f"{res.algoritmo} ({_texto_de_valor(valores[res.algoritmo], criterio)})" for res in otros])
    return f"{ganador.algoritmo} tuvo {_MENOR[criterio]} ({propio}), frente a {frente}."


def _frase_de_empate(nombres: list[str], minimo: float, criterio: str) -> str:
    if criterio == "tiempo":
        return (
            f"{_unir(nombres)} empatan en tiempo: la diferencia es menor al "
            f"{formatear_numero(TOLERANCIA_DE_TIEMPO * 100)} %, que es ruido de la medición."
        )
    return f"{_unir(nombres)} empatan en {_EMPATE_EN[criterio]} ({_texto_de_valor(minimo, criterio)})."


@dataclass(frozen=True)
class _Garantia:
    """Si la ruta de un algoritmo es óptima demostrada y en qué (``pasos`` o ``costo``)."""

    demostrada: bool
    sobre: str
    motivo: str


def _costo_uniforme(hechos: Hechos) -> bool:
    return hechos.get("costo_uniforme") is True or hechos.get("ponderado") is False


def _garantia(res: ResultadoBusqueda, sobre: str, hechos: Hechos) -> _Garantia:
    """La garantía del algoritmo de ``res`` sobre ``sobre`` (``pasos`` o ``costo``), según ``hechos``."""
    nombre = res.algoritmo
    uniforme = _costo_uniforme(hechos)
    no_negativos = hechos.get("costos_no_negativos") is not False
    if nombre == "BFS":
        if sobre == "pasos":
            return _Garantia(True, sobre, "BFS minimiza el número de pasos")
        if uniforme:
            return _Garantia(True, sobre, "con costo uniforme, el menor número de pasos es también el menor costo")
        return _Garantia(False, sobre, "BFS minimiza pasos, no costo")
    if nombre in ("UCS", "A*"):
        return _garantia_de_costo_minimo(nombre, sobre, hechos, uniforme, no_negativos)
    if nombre == "Greedy":
        return _Garantia(False, sobre, "Greedy se guía solo por h(n) y no garantiza ni el menor costo ni pocos pasos")
    if nombre == "DFS":
        return _Garantia(False, sobre, "DFS no garantiza ni pocos pasos ni bajo costo")
    return _Garantia(False, sobre, f"no se conoce una garantía para {nombre}")


def _garantia_de_costo_minimo(
    nombre: str, sobre: str, hechos: Hechos, uniforme: bool, no_negativos: bool
) -> _Garantia:
    """UCS y A* garantizan el menor costo (A* solo con h admisible); los pasos, con costo uniforme."""
    if not no_negativos:
        return _Garantia(False, sobre, f"con costos negativos {nombre} no garantiza el menor costo")
    if nombre == "A*":
        admisible = hechos.get("heuristica_admisible")
        if admisible is False:
            return _Garantia(False, sobre, "su heurística no es admisible")
        if admisible is not True:
            return _Garantia(False, sobre, "no se verificó que su heurística sea admisible")
    if sobre == "costo":
        causa = "UCS garantiza" if nombre == "UCS" else "A* con heurística admisible garantiza"
        return _Garantia(True, sobre, f"{causa} el menor costo con costos no negativos")
    if uniforme:
        return _Garantia(True, sobre, "con costo uniforme, el menor costo es también el de menos pasos")
    return _Garantia(False, sobre, f"{nombre} minimiza el costo, no los pasos")


def _limitaciones_de_medicion(criterio: str, sin_medir: list[ResultadoBusqueda]) -> list[str]:
    if criterio != "tiempo":
        return []
    frases = [
        "El tiempo es la mediana de varias corridas en esta máquina y varía con la carga; "
        f"una diferencia menor al {formatear_numero(TOLERANCIA_DE_TIEMPO * 100)} % se toma como empate."
    ]
    if sin_medir:
        nombres = _unir([res.algoritmo for res in sin_medir])
        verbo = "compite" if len(sin_medir) == 1 else "compiten"
        frases.append(f"{nombres} sin tiempo medido: no {verbo} por tiempo.")
    return frases


def _limitaciones_de_la_comparacion(
    candidatos: list[ResultadoBusqueda],
    ganadores: list[ResultadoBusqueda],
    criterio: str,
    hechos: Hechos,
) -> list[str]:
    """Lo que los números dicen de otro criterio y las garantías que los resultados contradicen."""
    frases = []
    mejor_costo = min(res.costo for res in candidatos)
    con_mejor_costo = next(res for res in candidatos if _iguales(res.costo, mejor_costo))
    if criterio == "pasos":
        caros = [res for res in ganadores if res.costo > mejor_costo and not _iguales(res.costo, mejor_costo)]
        if caros:
            rutas = _unir([f"{res.algoritmo} ({formatear_numero(res.costo)})" for res in caros])
            verbo = "cuesta" if len(caros) == 1 else "cuestan"
            frases.append(
                f"Menos pasos no es menor costo: la ruta de {rutas} {verbo} más que la de "
                f"{con_mejor_costo.algoritmo} ({formatear_numero(mejor_costo)})."
            )
    if criterio == "costo":
        menos_pasos = min(len(res.ruta) for res in candidatos) - 1
        con_menos_pasos = next(res for res in candidatos if len(res.ruta) - 1 == menos_pasos)
        largos = [res for res in ganadores if len(res.ruta) - 1 > menos_pasos]
        if largos:
            rutas = _unir([f"{res.algoritmo} ({len(res.ruta) - 1})" for res in largos])
            verbo = "tiene" if len(largos) == 1 else "tienen"
            frases.append(
                f"Menor costo no es menos pasos: la ruta de {rutas} {verbo} más pasos que la de "
                f"{con_menos_pasos.algoritmo} ({menos_pasos})."
            )
    for res in candidatos:
        garantia = _garantia(res, "costo", hechos)
        if garantia.demostrada and res.costo > mejor_costo and not _iguales(res.costo, mejor_costo):
            frases.append(
                f"La garantía de {res.algoritmo} (menor costo) se contradice con el resultado: "
                f"{con_mejor_costo.algoritmo} encontró {formatear_numero(mejor_costo)} y "
                f"{res.algoritmo}, {formatear_numero(res.costo)}. Revisa la heurística o los costos."
            )
    return frases


def _frase_del_experimento(
    experimento: Experimento, resultados: Sequence[ResultadoBusqueda], favorecidos: list[str]
) -> str:
    """Qué pedía el experimento y, si estaban sus algoritmos, si el principal quedó entre los favorecidos."""
    ejecutados = {res.algoritmo for res in resultados}
    pedidos = [experimento.principal, *experimento.contrastes]
    faltan = [nombre for nombre in pedidos if nombre not in ejecutados]
    frase = f"Experimento {experimento.id} ({experimento.titulo})."
    if faltan:
        verbo = "falta" if len(faltan) == 1 else "faltan"
        return f"{frase} Para compararlo {verbo} {_unir(faltan)}."
    entre = "quedó" if experimento.principal in favorecidos else "no quedó"
    return f"{frase} {experimento.principal} {entre} entre los favorecidos por este criterio."
