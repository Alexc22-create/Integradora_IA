"""Experimentos que propone el sistema experto: pregunta, hipótesis, contrastes y descartes.

El motor (``motor.inferir``) dice qué algoritmos sirven para el problema; este módulo da el
paso siguiente que pide el manual: qué **comparar** y qué esperar antes de ejecutar. Cada
``Experimento`` del ``CATALOGO_EXPERIMENTOS`` es una plantilla; ``proponer_experimento`` elige
la que corresponde a la inferencia y la completa con los hechos del problema:

- ``principal``: el algoritmo que se quiere evaluar; ``contrastes``: contra quién se compara
  (siempre algoritmos compatibles); ``alternativas``: otros compatibles que no entran al
  experimento y que el usuario podría añadir;
- ``hipotesis``: se escribe antes de ejecutar nada, con lo que se sabe del problema (por
  ejemplo, si la heurística es admisible). La ejecución la confirma o la refuta;
- ``descartados``: algoritmo -> por qué no puede entrar (falta h(n), costos negativos...), y
  ``datos_requeridos``: lo que habría que añadir al archivo para poder compararlo;
- ``reglas``: las reglas disparadas de la inferencia que nombran a los algoritmos del experimento.

Lo que devuelve ``proponer_experimento`` es una copia: modificarlo no cambia el catálogo.
"""
from dataclasses import dataclass, field, replace

from integradora.experto.hechos import OPCIONES_META, Hechos
from integradora.experto.motor import ResultadoInferencia
from integradora.experto.reglas import ALGORITMOS_A, REGLAS


@dataclass(frozen=True)
class Experimento:
    """Un experimento: qué se compara, qué se espera y qué se mide."""

    id: str
    titulo: str
    pregunta: str
    hipotesis: str
    principal: str
    contrastes: tuple[str, ...] = ()
    alternativas: tuple[str, ...] = ()
    metricas: tuple[str, ...] = ()
    condiciones: tuple[str, ...] = ()
    reglas: tuple[str, ...] = ()
    descartados: dict[str, str] = field(default_factory=dict)
    datos_requeridos: tuple[str, ...] = ()


_METRICAS_DE_RUTA = (
    "costo de la ruta",
    "nodos expandidos",
    "nodos generados",
    "tiempo de ejecución",
)

# Las plantillas: lo que no depende del problema. La hipótesis de aquí es la general; la que
# devuelve ``proponer_experimento`` la reescribe con los hechos del problema.
CATALOGO_EXPERIMENTOS: tuple[Experimento, ...] = (
    Experimento(
        id="E1",
        titulo="BFS contra DFS: orden y expansión",
        pregunta="¿Cuántos pasos tiene la ruta que encuentra cada uno y cuántos nodos explora "
        "antes de llegar al objetivo?",
        hipotesis="BFS encuentra la ruta con menos pasos; DFS puede encontrar una más larga, "
        "pero se interna por una rama y a veces explora menos.",
        principal="BFS",
        contrastes=("DFS",),
        metricas=("número de pasos", "orden de expansión", *_METRICAS_DE_RUTA),
        condiciones=(
            "mismo inicio y mismo objetivo en ambos algoritmos",
            "mismo orden de vecinos (el del archivo)",
        ),
    ),
    Experimento(
        id="E2",
        titulo="UCS contra BFS y DFS: el efecto de ignorar los pesos",
        pregunta="¿Cuánto más cara es la ruta de BFS y DFS, que ignoran los costos de las "
        "aristas, que la de UCS?",
        hipotesis="UCS encuentra la ruta de menor costo; BFS y DFS ignoran los pesos y su ruta "
        "puede costar más aunque tenga menos pasos.",
        principal="UCS",
        contrastes=("BFS", "DFS"),
        metricas=("número de pasos", *_METRICAS_DE_RUTA),
        condiciones=(
            "costos no negativos",
            "mismo inicio y mismo objetivo en los tres algoritmos",
        ),
    ),
    Experimento(
        id="E3",
        titulo="A* contra UCS y Greedy: qué aporta la heurística",
        pregunta="¿Cuántos nodos ahorra la h(n) y qué pasa con el costo de la ruta?",
        hipotesis="Con una h(n) admisible, A* encuentra una ruta del mismo costo que UCS "
        "expandiendo menos nodos; Greedy expande aún menos, pero no garantiza el menor costo.",
        principal="A*",
        contrastes=("UCS", "Greedy"),
        metricas=("diferencia de costo contra UCS", *_METRICAS_DE_RUTA),
        condiciones=(
            "h(n) definida para el objetivo elegido",
            "costos no negativos",
            "A* solo garantiza el menor costo si la h(n) es admisible",
        ),
    ),
    Experimento(
        id="E4",
        titulo="Greedy contra A*: velocidad contra calidad de la ruta",
        pregunta="¿Cuánto más rápido llega Greedy al objetivo y cuánto más cara es su ruta?",
        hipotesis="Greedy llega al objetivo expandiendo menos nodos que A*, pero su ruta puede "
        "costar más.",
        principal="Greedy",
        contrastes=("A*",),
        metricas=("diferencia de costo contra A*", *_METRICAS_DE_RUTA),
        condiciones=(
            "h(n) definida para el objetivo elegido",
            "costos no negativos",
            "mismo inicio y mismo objetivo en ambos algoritmos",
        ),
    ),
    Experimento(
        id="E5",
        titulo="Hill Climbing contra genético en N corridas",
        pregunta="¿Llega el Hill Climbing (con laterales y reinicios) al mismo valor que el "
        "genético, con cuántas evaluaciones y cuánto cambia el resultado de una corrida a otra?",
        hipotesis="El Hill Climbing sube rápido pero puede quedarse en un óptimo local; los "
        "reinicios lo ayudan y el genético, que explora más, debería variar menos entre corridas "
        "a costa de más evaluaciones.",
        principal="Hill Climbing",
        contrastes=("Genético",),
        metricas=(
            "mejor valor de cada corrida",
            "media y desviación estándar del mejor valor",
            "evaluaciones de la función",
            "pasos del Hill Climbing y generaciones del genético hasta converger",
            "tiempo de ejecución",
        ),
        condiciones=(
            "N corridas (por ejemplo 10) con las mismas semillas en los dos algoritmos",
            "mismo problema y mismo objetivo (maximizar o minimizar)",
            "parámetros fijos en todas las corridas (laterales, reinicios y pasos del Hill "
            "Climbing; población, generaciones, cruce, mutación y elitismo del genético)",
        ),
    ),
)

_POR_ID = {experimento.id: experimento for experimento in CATALOGO_EXPERIMENTOS}

# Las metas en las que importa poder comparar con la heurística.
_METAS_CON_HEURISTICA = ("menor_costo", "evaluar_heuristica")


def _validar(hechos: Hechos) -> tuple[str, str]:
    tipo, meta = hechos.get("tipo"), hechos.get("meta")
    if tipo not in OPCIONES_META:
        raise ValueError(
            f"El tipo de problema {tipo!r} no es válido. Los válidos son: "
            f"{', '.join(OPCIONES_META)}."
        )
    if meta not in OPCIONES_META[tipo]:
        raise ValueError(
            f"La meta {meta!r} no es válida para un problema de tipo {tipo!r}. Las válidas "
            f"son: {', '.join(OPCIONES_META[tipo])}."
        )
    return tipo, meta


def _hipotesis_de_la_heuristica(hechos: Hechos) -> str:
    """La hipótesis de E3: depende de si la h(n) es admisible."""
    admisible = hechos.get("heuristica_admisible")
    if admisible is True:
        return _POR_ID["E3"].hipotesis
    if admisible is False:
        return (
            "La h(n) sobreestima la distancia real en algún nodo (no es admisible): A* ya no "
            "garantiza el menor costo y su ruta puede costar más que la de UCS; Greedy "
            "expandirá menos nodos que los dos."
        )
    return (
        "No se verificó si la h(n) es admisible. Si lo es, A* encuentra el mismo costo que "
        "UCS expandiendo menos nodos; si no, su ruta puede costar más. Greedy expandirá aún "
        "menos nodos sin garantizar el menor costo."
    )


def _hipotesis(id_experimento: str, hechos: Hechos, principal: str) -> str:
    """La hipótesis de la plantilla, ajustada a lo que se sabe del problema."""
    if id_experimento == "E1":
        otro = "DFS" if principal == "BFS" else "BFS"
        extra = (
            "Como no hay costos, la ruta con menos pasos es también la de menor costo."
            if hechos.get("costo_uniforme") is True
            else "Los costos no entran en esta comparación: ambos los ignoran."
        )
        mas_corta = (
            "BFS encuentra la ruta con menos pasos y DFS, una igual o más larga"
            if principal == "BFS"
            else "DFS encuentra una ruta rápido, aunque sea más larga, y BFS la de menos pasos"
        )
        return f"{mas_corta}; {principal} se contrasta con {otro}. {extra}"
    if id_experimento == "E3":
        return _hipotesis_de_la_heuristica(hechos)
    if id_experimento == "E5":
        donde = "el paisaje" if hechos.get("tipo") == "paisaje" else "la función objetivo"
        return (
            f"En {donde}, el Hill Climbing sube rápido pero puede quedarse en un óptimo local: "
            "sus reinicios lo ayudan a escapar, y el genético, que explora más estados a la "
            "vez, debería variar menos entre corridas con semillas distintas a costa de más "
            "evaluaciones."
        )
    return _POR_ID[id_experimento].hipotesis


def _razon_de_descarte(
    algoritmo: str, hechos: Hechos, inferencia: ResultadoInferencia, objetivo: str
) -> str:
    """Por qué ``algoritmo`` no entra al experimento, en palabras de quien carga el archivo."""
    if algoritmo in ("Greedy", "A*"):
        if hechos.get("heuristica_disponible") is False:
            return f"falta h(n) para el objetivo {objetivo}"
        if hechos.get("heuristica_corresponde_al_objetivo") is False:
            return f"la h(n) del archivo es de otro objetivo, no del objetivo {objetivo}"
        if (
            hechos.get("heuristica_disponible") is True
            and hechos.get("heuristica_corresponde_al_objetivo") is None
        ):
            return "falta elegir el objetivo para saber si la h(n) le sirve"
    return inferencia.excluidos.get(algoritmo, "ninguna regla lo hace compatible con este problema")


def _datos_requeridos(hechos: Hechos, meta: str, objetivo: str) -> tuple[str, ...]:
    """Lo que habría que añadir para poder comparar con Greedy y A*, si la meta lo pide."""
    if meta not in _METAS_CON_HEURISTICA:
        return ()
    if hechos.get("heuristica_disponible") is False:
        return (f"h(n) para el objetivo {objetivo}",)
    if hechos.get("heuristica_corresponde_al_objetivo") is False:
        return (f"h(n) definida para el objetivo {objetivo}",)
    if hechos.get("heuristica_disponible") is True and hechos.get(
        "heuristica_corresponde_al_objetivo"
    ) is None:
        return ("el objetivo elegido",)
    return ()


def _elegir(hechos: Hechos, meta: str, compatibles: set[str]) -> str | None:
    """El id del experimento que corresponde a una búsqueda, o ``None`` si no hay."""
    con_h = {"Greedy", "A*"} <= compatibles
    ponderado = hechos.get("ponderado") is True
    if con_h and (meta == "evaluar_heuristica" or (meta == "menor_costo" and ponderado)):
        return "E3"
    if con_h and meta == "ruta_cualquiera" and hechos.get("prioridad") == "velocidad":
        return "E4"
    if ponderado and "UCS" in compatibles and meta != "ruta_cualquiera":
        return "E2"
    if {"BFS", "DFS"} <= compatibles:
        return "E1"
    return None


def proponer_experimento(
    inferencia: ResultadoInferencia, objetivo: str | None = None
) -> Experimento | None:
    """El experimento que corresponde a ``inferencia``, o ``None`` si ninguno aplica.

    Elige por el tipo de problema, la meta y los hechos (qué algoritmos son compatibles).
    ``objetivo`` es solo el nombre del objetivo que se usa en los textos de los descartes
    (``"falta h(n) para el objetivo H"``); sin él se escribe "el objetivo elegido". Lanza
    ``ValueError`` si el tipo o la meta de los hechos no son válidos.
    """
    hechos = inferencia.hechos
    tipo, meta = _validar(hechos)
    compatibles = set(inferencia.compatibles)
    nombre = objetivo if objetivo else "elegido"

    if tipo in ("optimizacion", "paisaje"):
        id_experimento = "E5" if "Hill Climbing" in compatibles else None
    else:
        id_experimento = _elegir(hechos, meta, compatibles)
    if id_experimento is None:
        return None

    plantilla = _POR_ID[id_experimento]
    principal = plantilla.principal
    contrastes = plantilla.contrastes
    if id_experimento == "E1":  # el recomendado entre BFS y DFS es el principal
        if "DFS" in inferencia.recomendados and "BFS" not in inferencia.recomendados:
            principal, contrastes = "DFS", ("BFS",)
    contrastes = tuple(a for a in contrastes if a in compatibles)

    en_el_experimento = {principal, *contrastes}
    alternativas = tuple(
        a for a in ALGORITMOS_A if a in compatibles and a not in en_el_experimento
    ) if tipo not in ("optimizacion", "paisaje") else ()
    descartados = {
        a: _razon_de_descarte(a, hechos, inferencia, nombre)
        for a in ALGORITMOS_A
        if tipo not in ("optimizacion", "paisaje") and a not in compatibles
    }
    nombres = en_el_experimento | set(alternativas)
    reglas = tuple(
        regla.id
        for regla in REGLAS
        if any(traza.regla_id == regla.id for traza in inferencia.traza)
        and nombres
        & {
            *regla.efecto.compatibles,
            *regla.efecto.recomendados,
            *regla.efecto.advertir,
        }
        & en_el_experimento
    )
    return replace(
        plantilla,
        hipotesis=_hipotesis(id_experimento, hechos, principal),
        principal=principal,
        contrastes=contrastes,
        alternativas=alternativas,
        reglas=reglas,
        descartados=descartados,
        datos_requeridos=_datos_requeridos(hechos, meta, nombre) if descartados else (),
    )
