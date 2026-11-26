"""Base de conocimientos del sistema experto: las reglas SI-ENTONCES (diseño §8.3).

Cada ``Regla`` tiene un id, una fase, la descripción de su condición (el SI, escrita para
estudiantes), la condición como función de los hechos, su ``Efecto`` (el ENTONCES) y una
``razon``: una frase corta que la interfaz muestra tal cual al usuario.

Hay dos fases (las aplica ``motor.inferir``):

- ``derivar``: deducen hechos nuevos a partir de otros (R03 y R04). Solo pueden tener
  hechos en su efecto.
- ``concluir``: deciden qué algoritmos son compatibles, excluidos, recomendados o llevan una
  advertencia. Se evalúan una sola vez, con los hechos ya derivados.

Las condiciones leen los hechos con ``.get`` y comparan con ``is True`` o ``is False``: un
hecho ``None`` (no aplica o no se sabe) nunca cumple una prueba de verdadero ni de falso.

Para ampliar la base basta con añadir una ``Regla`` a ``REGLAS``; el motor no cambia.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from integradora.experto.hechos import Hechos

# Los algoritmos del Experimento A (búsqueda) y del B (optimización); este es el orden
# canónico de todas las listas que produce el motor.
ALGORITMOS_A = ("BFS", "DFS", "UCS", "Greedy", "A*")
ALGORITMOS_B = ("Hill Climbing", "Genético")
ALGORITMOS = ALGORITMOS_A + ALGORITMOS_B

Fase = Literal["derivar", "concluir"]
_FASES = ("derivar", "concluir")


@dataclass(frozen=True)
class Efecto:
    """Lo que concluye una regla: hechos nuevos y/o juicios sobre algoritmos.

    ``advertir`` son los algoritmos que reciben como advertencia la ``razon`` de la regla.
    """

    hechos: dict[str, Any] = field(default_factory=dict)
    compatibles: tuple[str, ...] = ()
    excluidos: tuple[str, ...] = ()
    recomendados: tuple[str, ...] = ()
    advertir: tuple[str, ...] = ()


@dataclass(frozen=True)
class Regla:
    """Una regla de la base de conocimientos; se rechaza si está mal formada."""

    id: str
    fase: Fase
    descripcion: str
    condicion: Callable[[Hechos], bool]
    efecto: Efecto
    razon: str

    def __post_init__(self) -> None:
        if self.fase not in _FASES:
            raise ValueError(
                f"La regla {self.id} tiene la fase {self.fase!r}; las válidas son "
                f"{' y '.join(map(repr, _FASES))}."
            )
        efecto = self.efecto
        juicios = (*efecto.compatibles, *efecto.excluidos, *efecto.recomendados, *efecto.advertir)
        if self.fase == "derivar" and juicios:
            raise ValueError(
                f"La regla {self.id} es de la fase 'derivar': solo puede derivar hechos."
            )
        desconocidos = [nombre for nombre in juicios if nombre not in ALGORITMOS]
        if desconocidos:
            raise ValueError(
                f"La regla {self.id} nombra algoritmos que no existen: {', '.join(desconocidos)}. "
                f"Los válidos son: {', '.join(ALGORITMOS)}."
            )


# Cómo se escriben los hechos que derivan o concluyen las reglas (el resto, con su nombre).
_ETIQUETAS_HECHOS = {
    "experimento": "experimento",
    "costo_uniforme": "costo uniforme",
    "heuristica_disponible": "heurística disponible",
    "heuristica_corresponde_al_objetivo": "heurística corresponde al objetivo",
    "heuristica_admisible": "heurística admisible",
}


def _valor(valor: Any) -> str:
    if valor is True:
        return "sí"
    if valor is False:
        return "no"
    return str(valor)


def describir_efecto(efecto: Efecto) -> str:
    """La conclusión de una regla en español, para la traza y para el documento exportado.

    Es el único lugar que genera ese texto: la traza del motor y la tabla del exportador
    llaman a esta función.
    """
    partes = []
    if efecto.hechos:
        hechos = ", ".join(
            f"{_ETIQUETAS_HECHOS.get(nombre, nombre)} = {_valor(valor)}"
            for nombre, valor in efecto.hechos.items()
        )
        partes.append(f"hechos: {hechos}")
    for titulo, algoritmos in (
        ("compatibles", efecto.compatibles),
        ("excluidos", efecto.excluidos),
        ("recomendados", efecto.recomendados),
        ("advertencia para", efecto.advertir),
    ):
        if algoritmos:
            partes.append(f"{titulo}: {', '.join(algoritmos)}")
    return "; ".join(partes) or "sin conclusiones"


def _heuristica_aplicable(hechos: Hechos) -> bool:
    """Hay h(n), está definida para el objetivo pedido y los costos no son negativos."""
    return (
        hechos.get("heuristica_disponible") is True
        and hechos.get("heuristica_corresponde_al_objetivo") is True
        and hechos.get("costos_no_negativos") is True
    )


def _menor_costo_con_costos(hechos: Hechos) -> bool:
    """El problema tiene costos y el usuario quiere la ruta de menor costo."""
    return hechos.get("ponderado") is True and hechos.get("meta") == "menor_costo"


def _ruta_cualquiera_con_prisa(hechos: Hechos) -> bool:
    """Al usuario le sirve cualquier ruta y prefiere velocidad."""
    return hechos.get("meta") == "ruta_cualquiera" and hechos.get("prioridad") == "velocidad"


REGLAS: list[Regla] = [
    Regla(
        "R01",
        "concluir",
        "el tipo de problema es optimización o paisaje discreto",
        lambda h: h.get("tipo") in ("optimizacion", "paisaje"),
        Efecto(
            hechos={"experimento": "B"},
            compatibles=("Hill Climbing", "Genético"),
            recomendados=("Hill Climbing", "Genético"),
        ),
        "Una función objetivo (o un paisaje de valores) no es un grafo: se optimiza con una "
        "búsqueda local (Hill Climbing, con laterales y reinicios) y con el algoritmo "
        "genético, y se comparan (Experimento B).",
    ),
    Regla(
        "R02",
        "concluir",
        "el tipo de problema es árbol, grafo o laberinto",
        lambda h: h.get("tipo") in ("arbol", "grafo", "laberinto"),
        Efecto(hechos={"experimento": "A"}, compatibles=("BFS", "DFS")),
        "BFS y DFS solo necesitan conocer los vecinos de cada nodo, así que sirven en "
        "cualquier árbol, grafo o laberinto (Experimento A).",
    ),
    Regla(
        "R03",
        "derivar",
        "el tipo de problema es laberinto",
        lambda h: h.get("tipo") == "laberinto",
        Efecto(
            hechos={
                "heuristica_disponible": True,
                "heuristica_corresponde_al_objetivo": True,
                "heuristica_admisible": True,
            }
        ),
        "En un laberinto, el menor costo de un movimiento multiplicado por la distancia en "
        "movimientos (Manhattan con 4, Chebyshev con 8) nunca sobreestima el camino real "
        "hacia cualquier objetivo.",
    ),
    Regla(
        "R04",
        "derivar",
        "el problema no tiene costos (no es ponderado)",
        lambda h: h.get("ponderado") is False,
        Efecto(hechos={"costo_uniforme": True}),
        "Sin costos, cada paso cuesta lo mismo.",
    ),
    Regla(
        "R05",
        "concluir",
        "los costos no son negativos (o el problema no tiene costos)",
        lambda h: h.get("costos_no_negativos") is True,
        Efecto(compatibles=("UCS",)),
        "UCS (Dijkstra) funciona cuando ningún costo es negativo.",
    ),
    Regla(
        "R06",
        "concluir",
        "hay costos negativos",
        lambda h: h.get("costos_no_negativos") is False,
        Efecto(excluidos=("UCS", "Greedy", "A*")),
        "Hay costos negativos: UCS (Dijkstra) y A* exigen costos ≥ 0. Greedy no lo exige y "
        "termina igual, pero la aplicación también lo excluye con costos negativos por "
        "decisión de diseño.",
    ),
    Regla(
        "R07",
        "concluir",
        "hay una heurística h(n) para el objetivo elegido y los costos no son negativos",
        _heuristica_aplicable,
        Efecto(compatibles=("Greedy", "A*")),
        "Greedy y A* pueden usar la h(n) disponible: está definida para este objetivo y "
        "los costos no son negativos.",
    ),
    Regla(
        "R08",
        "concluir",
        "hay una heurística h(n), pero está definida para otro objetivo",
        lambda h: (
            h.get("heuristica_disponible") is True
            and h.get("heuristica_corresponde_al_objetivo") is False
        ),
        Efecto(excluidos=("Greedy", "A*")),
        "La h(n) del archivo está definida para otro objetivo, así que Greedy y A* no "
        "pueden usarla aquí.",
    ),
    Regla(
        "R09",
        "concluir",
        "el problema no trae una heurística h(n)",
        lambda h: h.get("heuristica_disponible") is False,
        Efecto(excluidos=("Greedy", "A*")),
        "Greedy y A* necesitan una heurística y no hay h(n) en el JSON.",
    ),
    Regla(
        "R10",
        "concluir",
        "el costo es uniforme y la meta es menos pasos o menor costo",
        lambda h: h.get("costo_uniforme") is True
        and h.get("meta") in ("menos_pasos", "menor_costo"),
        Efecto(recomendados=("BFS",)),
        "Con costo uniforme, la ruta con menos pasos es también la de menor costo, y BFS "
        "siempre la encuentra.",
    ),
    Regla(
        "R11",
        "concluir",
        "el problema tiene costos y la meta es el menor costo",
        _menor_costo_con_costos,
        Efecto(recomendados=("UCS",)),
        "UCS siempre encuentra la ruta de menor costo, porque expande primero lo más barato.",
    ),
    Regla(
        "R11b",
        "concluir",
        "el problema tiene costos, la meta es el menor costo y hay una heurística "
        "admisible para el objetivo elegido, con costos no negativos",
        lambda h: (
            _menor_costo_con_costos(h)
            and _heuristica_aplicable(h)
            and h.get("heuristica_admisible") is True
        ),
        Efecto(recomendados=("A*",)),
        "Con una heurística admisible, A* también garantiza el menor costo y suele "
        "expandir menos nodos que UCS.",
    ),
    Regla(
        "R12",
        "concluir",
        "el problema tiene costos y la meta es menos pasos",
        lambda h: h.get("ponderado") is True and h.get("meta") == "menos_pasos",
        Efecto(recomendados=("BFS",), advertir=("BFS",)),
        "BFS minimiza los pasos, pero ignora costos: la ruta con menos pasos puede salir "
        "más cara.",
    ),
    Regla(
        "R13",
        "concluir",
        "la meta es una ruta cualquiera y se prefiere velocidad",
        _ruta_cualquiera_con_prisa,
        Efecto(recomendados=("DFS",)),
        "DFS se interna por una rama sin revisar todo el nivel, así que suele hallar una "
        "ruta rápido, aunque no sea la mejor.",
    ),
    Regla(
        "R13b",
        "concluir",
        "la meta es una ruta cualquiera, se prefiere velocidad y hay una heurística h(n) "
        "para el objetivo elegido, con costos no negativos",
        lambda h: _ruta_cualquiera_con_prisa(h) and _heuristica_aplicable(h),
        Efecto(recomendados=("Greedy",)),
        "Greedy se guía solo por h(n), así que suele llegar rápido al objetivo, aunque no "
        "garantice la mejor ruta.",
    ),
    Regla(
        "R14",
        "concluir",
        "la heurística no es admisible (sobreestima la distancia real en algún nodo)",
        lambda h: h.get("heuristica_admisible") is False,
        Efecto(advertir=("A*",)),
        "A* no garantiza ruta óptima: la heurística sobreestima la distancia real en "
        "algún nodo (no es admisible).",
    ),
    Regla(
        "R15",
        "concluir",
        "el problema tiene costos y la meta es el menor costo",
        _menor_costo_con_costos,
        Efecto(advertir=("BFS", "DFS")),
        "BFS y DFS no garantizan el menor costo porque no tienen en cuenta los costos de "
        "las aristas.",
    ),
    Regla(
        "R16",
        "concluir",
        "la meta es evaluar la heurística y hay una h(n) para el objetivo elegido, con costos "
        "no negativos",
        lambda h: h.get("meta") == "evaluar_heuristica" and _heuristica_aplicable(h),
        Efecto(recomendados=("Greedy", "A*")),
        "Para medir qué tan buena es la h(n) hay que ejecutar los dos algoritmos que la usan: "
        "Greedy (solo h) y A* (g + h), y comparar sus rutas y expansiones.",
    ),
]
