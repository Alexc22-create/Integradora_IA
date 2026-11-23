"""Motor de inferencia del sistema experto: encadenamiento hacia adelante en dos estratos.

``inferir`` recibe los hechos de ``hechos.analizar`` y las dos respuestas del usuario
(``meta`` y ``prioridad``) y aplica las reglas de ``reglas.REGLAS``:

1. Estrato *derivar*: aplica las reglas que deducen hechos hasta llegar a un punto fijo.
   Una regla se dispara (y entra en la traza) solo si su condición se cumple y su efecto
   cambia algún hecho; cada regla se dispara a lo sumo una vez, así que el estrato siempre
   termina aunque dos reglas se contradigan.
2. Estrato *concluir*: evalúa cada regla una sola vez, en el orden de ``REGLAS``, sobre los
   hechos que dejó el estrato anterior. Toda regla cuya condición se cumple se dispara.

Al terminar, un algoritmo excluido gana: no es compatible, ni recomendado, ni lleva
advertencias (estas quedan en la traza). Los recomendados son siempre compatibles. Las
listas siguen el orden de ``reglas.ALGORITMOS``, nunca el orden en que se dispararon las
reglas, y un algoritmo que ninguna regla nombra no aparece en ninguna.
"""
from dataclasses import dataclass

from integradora.experto.hechos import OPCIONES_META, Hechos
from integradora.experto.reglas import ALGORITMOS, REGLAS, Efecto, Regla, describir_efecto

PRIORIDADES = ("velocidad", "garantia")


@dataclass(frozen=True)
class Traza:
    """Una regla disparada: qué la disparó, qué concluyó y por qué (textos para la interfaz)."""

    regla_id: str
    condicion: str
    conclusion: str
    razon: str


@dataclass
class ResultadoInferencia:
    """Lo que recomienda el sistema experto.

    - ``hechos``: la memoria de trabajo final (los hechos de ``analizar``, ``meta``,
      ``prioridad`` y lo que derivaron o concluyeron las reglas).
    - ``compatibles`` y ``recomendados``: algoritmos, en el orden de ``ALGORITMOS``.
    - ``excluidos``: algoritmo -> razones de las reglas que lo excluyen, unidas con un espacio.
    - ``advertencias``: algoritmo -> razones de las reglas que advierten sobre él. Solo
      tiene claves de algoritmos no excluidos que tengan al menos una advertencia.
    - ``traza``: las reglas disparadas, primero las de derivar y luego las de concluir.
    """

    hechos: Hechos
    compatibles: list[str]
    excluidos: dict[str, str]
    recomendados: list[str]
    advertencias: dict[str, list[str]]
    traza: list[Traza]


def inferir(hechos: Hechos, meta: str, prioridad: str) -> ResultadoInferencia:
    """Aplica la base de conocimientos a ``hechos`` (los de ``analizar``) y a las respuestas.

    ``meta`` debe ser una de ``OPCIONES_META[hechos["tipo"]]`` y ``prioridad``, una de
    ``PRIORIDADES``; si no, lanza ``ValueError``. No modifica ``hechos``: trabaja sobre una
    copia. ``ruta_cualquiera`` con ``garantia`` es una entrada válida que no tiene
    recomendación.
    """
    _validar(hechos, meta, prioridad)
    memoria = {**hechos, "meta": meta, "prioridad": prioridad}
    traza: list[Traza] = []
    _derivar(memoria, traza)
    return _concluir(memoria, traza)


def _validar(hechos: Hechos, meta: str, prioridad: str) -> None:
    tipo = hechos.get("tipo")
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
    if prioridad not in PRIORIDADES:
        raise ValueError(
            f"La prioridad {prioridad!r} no es válida. Las válidas son: {', '.join(PRIORIDADES)}."
        )


def _traza(regla: Regla) -> Traza:
    return Traza(regla.id, regla.descripcion, describir_efecto(regla.efecto), regla.razon)


_AUSENTE = object()


def _aporta_hechos(memoria: Hechos, efecto: Efecto) -> bool:
    """Cierto si aplicar ``efecto`` cambiaría algún hecho de ``memoria``."""
    return any(memoria.get(nombre, _AUSENTE) != valor for nombre, valor in efecto.hechos.items())


def _derivar(memoria: Hechos, traza: list[Traza]) -> None:
    """Estrato 1: aplica las reglas de derivar sobre ``memoria`` hasta el punto fijo."""
    pendientes = [regla for regla in REGLAS if regla.fase == "derivar"]
    hubo_cambios = True
    while hubo_cambios:
        hubo_cambios = False
        for regla in list(pendientes):
            if regla.condicion(memoria) and _aporta_hechos(memoria, regla.efecto):
                memoria.update(regla.efecto.hechos)
                traza.append(_traza(regla))
                pendientes.remove(regla)  # cada regla se dispara a lo sumo una vez
                hubo_cambios = True


def _concluir(memoria: Hechos, traza: list[Traza]) -> ResultadoInferencia:
    """Estrato 2: evalúa cada regla de concluir una vez y arma el resultado."""
    finales = dict(memoria)  # las condiciones ven los hechos del punto fijo del estrato 1
    compatibles: set[str] = set()
    recomendados: set[str] = set()
    excluidos: dict[str, list[str]] = {}
    advertencias: dict[str, list[str]] = {}

    for regla in REGLAS:
        if regla.fase != "concluir" or not regla.condicion(finales):
            continue
        traza.append(_traza(regla))
        efecto = regla.efecto
        memoria.update(efecto.hechos)
        compatibles.update(efecto.compatibles)
        recomendados.update(efecto.recomendados)
        for algoritmo in efecto.excluidos:
            excluidos.setdefault(algoritmo, []).append(regla.razon)
        for algoritmo in efecto.advertir:
            advertencias.setdefault(algoritmo, []).append(regla.razon)

    compatibles_finales = [a for a in ALGORITMOS if a in compatibles and a not in excluidos]
    return ResultadoInferencia(
        hechos=memoria,
        compatibles=compatibles_finales,
        excluidos={a: " ".join(excluidos[a]) for a in ALGORITMOS if a in excluidos},
        recomendados=[a for a in compatibles_finales if a in recomendados],
        advertencias={
            a: advertencias[a] for a in ALGORITMOS if a in advertencias and a not in excluidos
        },
        traza=traza,
    )
