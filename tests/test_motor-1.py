"""Pruebas de la base de conocimientos, el motor de inferencia y el exportador."""
import copy
import re
import subprocess
import sys
from pathlib import Path

import pytest

from integradora.datos.cargador import cargar_ejemplo
from integradora.experto import exportar, motor
from integradora.experto.exportar import exportar_base_conocimientos, main
from integradora.experto.hechos import OPCIONES_META, analizar
from integradora.experto.motor import PRIORIDADES, ResultadoInferencia, Traza, inferir
from integradora.experto.reglas import (
    ALGORITMOS,
    ALGORITMOS_A,
    ALGORITMOS_B,
    REGLAS,
    Efecto,
    Regla,
    describir_efecto,
)
from tests.utiles import con_limite, ejemplos_validos, objetivos_validos, problema_grafo

EJEMPLOS = ejemplos_validos()
CINCO = ["BFS", "DFS", "UCS", "Greedy", "A*"]
RAIZ = Path(__file__).resolve().parents[1]


def _hechos(tipo, **cambios):
    """Hechos escritos a mano: lo que no se da vale ``None``, como en ``analizar``."""
    vacios = analizar(cargar_ejemplo("optimizacion_funcion.json").problema)
    return {**vacios, "tipo": tipo, **cambios}


def _inferir(ejemplo, objetivo, meta, prioridad="garantia"):
    """El motor sobre un archivo de ``ejemplos_json/``, como lo llamará la interfaz."""
    return inferir(analizar(cargar_ejemplo(ejemplo).problema, objetivo), meta, prioridad)


def _ids(resultado):
    return [traza.regla_id for traza in resultado.traza]


def _regla(id_regla):
    return next(regla for regla in REGLAS if regla.id == id_regla)


# --- Los casos de la base de conocimientos --------------------------------------------------


def test_laberinto_menor_costo():
    resultado = _inferir("laberinto_clase.json", (0, 0), "menor_costo")
    assert resultado.compatibles == CINCO
    assert resultado.recomendados == ["BFS"]
    assert {"R03", "R04", "R10"} <= set(_ids(resultado))


def test_grafo_lista_sin_heuristica():
    resultado = _inferir("grafo_lista.json", "H", "menor_costo")
    assert resultado.compatibles == ["BFS", "DFS", "UCS"]
    assert "no hay h(n) en el JSON" in resultado.excluidos["Greedy"]
    assert "no hay h(n) en el JSON" in resultado.excluidos["A*"]
    assert resultado.recomendados == ["BFS"]


def test_grafo_costos_menor_costo():
    resultado = _inferir("grafo_costos.json", "H", "menor_costo")
    assert resultado.recomendados == ["UCS"]
    assert resultado.advertencias["BFS"] == [_regla("R15").razon]
    assert resultado.advertencias["DFS"] == [_regla("R15").razon]


def test_extendido_menor_costo():
    resultado = _inferir("grafo_extendido.json", "H", "menor_costo")
    assert resultado.compatibles == CINCO
    assert resultado.recomendados == ["UCS", "A*"]
    assert "R14" not in _ids(resultado)
    assert "A*" not in resultado.advertencias


def test_heuristica_no_admisible():
    problema = cargar_ejemplo("grafo_extendido.json").problema
    problema.heuristica.valores["A"] = 10.0  # la distancia real de A a H es 9
    resultado = inferir(analizar(problema, "H"), "menor_costo", "garantia")
    assert _regla("R14").razon in resultado.advertencias["A*"]
    assert "no garantiza ruta óptima" in _regla("R14").razon
    assert resultado.recomendados == ["UCS"]  # sin garantía, A* ya no se recomienda


def test_heuristica_de_otro_objetivo():
    resultado = _inferir("grafo_extendido.json", "G", "menor_costo")
    assert "otro objetivo" in resultado.excluidos["A*"]
    assert "otro objetivo" in resultado.excluidos["Greedy"]
    assert resultado.compatibles == ["BFS", "DFS", "UCS"]


def test_costos_negativos():
    problema = problema_grafo({"A": {"B": -1}, "B": {}})
    resultado = inferir(analizar(problema, "B"), "menor_costo", "garantia")
    assert set(resultado.excluidos) == {"UCS", "Greedy", "A*"}
    assert resultado.compatibles == ["BFS", "DFS"]


def test_ruta_cualquiera_velocidad():
    resultado = _inferir("grafo_extendido.json", "H", "ruta_cualquiera", "velocidad")
    assert resultado.recomendados == ["DFS", "Greedy"]


def test_menos_pasos_ponderado():
    resultado = _inferir("grafo_costos.json", "H", "menos_pasos")
    assert resultado.recomendados == ["BFS"]
    assert any("ignora costos" in aviso for aviso in resultado.advertencias["BFS"])


def test_optimizacion():
    resultado = _inferir("optimizacion_funcion.json", None, "optimizar", "velocidad")
    assert resultado.compatibles == ["Hill Climbing", "Genético"]
    assert resultado.recomendados == ["Hill Climbing", "Genético"]
    assert resultado.excluidos == {} and resultado.advertencias == {}
    assert _ids(resultado) == ["R01"]
    assert resultado.hechos["experimento"] == "B"


def test_determinista():
    hechos = analizar(cargar_ejemplo("grafo_extendido.json").problema, "H")
    primero = inferir(hechos, "menor_costo", "garantia")
    segundo = inferir(hechos, "menor_costo", "garantia")
    assert isinstance(primero, ResultadoInferencia)
    assert primero == segundo and primero is not segundo


def test_ruta_cualquiera_con_garantia_no_tiene_recomendacion():
    # Una ruta cualquiera no necesita garantía: es una entrada válida y la interfaz avisa.
    resultado = _inferir("grafo_extendido.json", "H", "ruta_cualquiera", "garantia")
    assert resultado.recomendados == []
    assert resultado.compatibles == CINCO


# --- Una prueba por regla: está en la traza justo cuando se cumple su condición -------------

OPTIMIZACION = _hechos("optimizacion")
SIN_COSTOS = _hechos(
    "grafo", ponderado=False, costos_no_negativos=True, heuristica_disponible=False
)
CON_COSTOS = _hechos(
    "grafo", ponderado=True, costos_no_negativos=True, heuristica_disponible=False
)
CON_H = _hechos(
    "grafo",
    ponderado=True,
    costos_no_negativos=True,
    heuristica_disponible=True,
    heuristica_corresponde_al_objetivo=True,
    heuristica_admisible=True,
)
LABERINTO = analizar(cargar_ejemplo("laberinto_notas.json").problema, (0, 0))
NEGATIVOS = {"costos_no_negativos": False}
OTRO_OBJETIVO = {"heuristica_corresponde_al_objetivo": False}
SIN_SABER_OBJETIVO = {"heuristica_corresponde_al_objetivo": None}


def _caso(id_regla, descripcion, hechos, meta, dispara, prioridad="garantia"):
    etiqueta = "se dispara" if dispara else "no se dispara"
    return pytest.param(
        id_regla, hechos, meta, prioridad, dispara, id=f"{id_regla} {etiqueta}: {descripcion}"
    )


CASOS_DE_REGLAS = [
    _caso("R01", "optimización", OPTIMIZACION, "optimizar", True),
    _caso("R01", "grafo", SIN_COSTOS, "menos_pasos", False),
    _caso("R02", "grafo", SIN_COSTOS, "menos_pasos", True),
    _caso("R02", "árbol", SIN_COSTOS | {"tipo": "arbol"}, "menos_pasos", True),
    _caso("R02", "laberinto", LABERINTO, "menos_pasos", True),
    _caso("R02", "optimización", OPTIMIZACION, "optimizar", False),
    _caso("R03", "laberinto", LABERINTO, "menos_pasos", True),
    _caso("R03", "grafo", SIN_COSTOS, "menos_pasos", False),
    _caso("R04", "sin costos", SIN_COSTOS, "menos_pasos", True),
    _caso("R04", "con costos", CON_COSTOS, "menos_pasos", False),
    _caso("R04", "optimización (ponderado desconocido)", OPTIMIZACION, "optimizar", False),
    _caso("R05", "costos no negativos", SIN_COSTOS, "menos_pasos", True),
    _caso("R05", "costos negativos", CON_COSTOS | NEGATIVOS, "menos_pasos", False),
    _caso("R05", "optimización (costos desconocidos)", OPTIMIZACION, "optimizar", False),
    _caso("R06", "negativos y ponderado", CON_COSTOS | NEGATIVOS, "menos_pasos", True),
    _caso("R06", "negativos sin ponderado", SIN_COSTOS | NEGATIVOS, "menos_pasos", True),
    _caso("R06", "costos no negativos", CON_COSTOS, "menos_pasos", False),
    _caso("R06", "optimización (costos desconocidos)", OPTIMIZACION, "optimizar", False),
    _caso("R07", "heurística completa", CON_H, "menos_pasos", True),
    _caso("R07", "de otro objetivo", CON_H | OTRO_OBJETIVO, "menos_pasos", False),
    _caso("R07", "objetivo desconocido", CON_H | SIN_SABER_OBJETIVO, "menos_pasos", False),
    _caso("R07", "costos negativos", CON_H | NEGATIVOS, "menos_pasos", False),
    _caso("R07", "sin heurística", CON_COSTOS, "menos_pasos", False),
    _caso("R08", "de otro objetivo", CON_H | OTRO_OBJETIVO, "menos_pasos", True),
    _caso("R08", "del objetivo", CON_H, "menos_pasos", False),
    _caso("R08", "objetivo desconocido", CON_H | SIN_SABER_OBJETIVO, "menos_pasos", False),
    _caso("R08", "sin heurística", CON_COSTOS, "menos_pasos", False),
    _caso("R09", "sin heurística", CON_COSTOS, "menos_pasos", True),
    _caso("R09", "con heurística", CON_H, "menos_pasos", False),
    _caso("R09", "optimización (heurística desconocida)", OPTIMIZACION, "optimizar", False),
    _caso("R09", "laberinto (R03 deriva la heurística)", LABERINTO, "menos_pasos", False),
    _caso("R10", "sin costos, menos pasos", SIN_COSTOS, "menos_pasos", True),
    _caso("R10", "sin costos, menor costo", SIN_COSTOS, "menor_costo", True),
    _caso("R10", "laberinto, menor costo", LABERINTO, "menor_costo", True),
    _caso("R10", "sin costos, ruta cualquiera", SIN_COSTOS, "ruta_cualquiera", False),
    _caso("R10", "con costos, menor costo", CON_COSTOS, "menor_costo", False),
    _caso("R11", "con costos, menor costo", CON_COSTOS, "menor_costo", True),
    _caso("R11", "con costos, menos pasos", CON_COSTOS, "menos_pasos", False),
    _caso("R11", "sin costos, menor costo", SIN_COSTOS, "menor_costo", False),
    _caso("R11b", "heurística admisible", CON_H, "menor_costo", True),
    _caso("R11b", "no admisible", CON_H | {"heuristica_admisible": False}, "menor_costo", False),
    _caso("R11b", "sin verificar", CON_H | {"heuristica_admisible": None}, "menor_costo", False),
    _caso("R11b", "de otro objetivo", CON_H | OTRO_OBJETIVO, "menor_costo", False),
    _caso("R11b", "costos negativos", CON_H | NEGATIVOS, "menor_costo", False),
    _caso("R11b", "laberinto: BFS ya es óptimo", LABERINTO, "menor_costo", False),
    _caso("R11b", "menos pasos", CON_H, "menos_pasos", False),
    _caso("R12", "con costos, menos pasos", CON_COSTOS, "menos_pasos", True),
    _caso("R12", "con costos, menor costo", CON_COSTOS, "menor_costo", False),
    _caso("R12", "sin costos, menos pasos", SIN_COSTOS, "menos_pasos", False),
    _caso("R13", "ruta cualquiera, velocidad", SIN_COSTOS, "ruta_cualquiera", True, "velocidad"),
    _caso("R13", "ruta cualquiera, garantía", SIN_COSTOS, "ruta_cualquiera", False, "garantia"),
    _caso("R13", "menos pasos, velocidad", SIN_COSTOS, "menos_pasos", False, "velocidad"),
    _caso("R13b", "heurística completa", CON_H, "ruta_cualquiera", True, "velocidad"),
    _caso("R13b", "laberinto", LABERINTO, "ruta_cualquiera", True, "velocidad"),
    _caso("R13b", "sin heurística", CON_COSTOS, "ruta_cualquiera", False, "velocidad"),
    _caso("R13b", "garantía", CON_H, "ruta_cualquiera", False, "garantia"),
    _caso("R13b", "de otro objetivo", CON_H | OTRO_OBJETIVO, "ruta_cualquiera", False, "velocidad"),
    _caso("R14", "no admisible", CON_H | {"heuristica_admisible": False}, "menos_pasos", True),
    _caso("R14", "admisible", CON_H, "menos_pasos", False),
    _caso("R14", "sin verificar", CON_H | {"heuristica_admisible": None}, "menos_pasos", False),
    _caso("R15", "con costos, menor costo", CON_COSTOS, "menor_costo", True),
    _caso("R15", "sin costos, menor costo", SIN_COSTOS, "menor_costo", False),
    _caso("R15", "con costos, menos pasos", CON_COSTOS, "menos_pasos", False),
    _caso("R16", "evaluar la heurística", CON_H, "evaluar_heuristica", True),
    _caso("R16", "laberinto", LABERINTO, "evaluar_heuristica", True),
    _caso("R16", "sin heurística", CON_COSTOS, "evaluar_heuristica", False),
    _caso("R16", "de otro objetivo", CON_H | OTRO_OBJETIVO, "evaluar_heuristica", False),
    _caso("R16", "costos negativos", CON_H | NEGATIVOS, "evaluar_heuristica", False),
    _caso("R16", "otra meta", CON_H, "menor_costo", False),
]


@pytest.mark.parametrize("id_regla, hechos, meta, prioridad, dispara", CASOS_DE_REGLAS)
def test_una_regla_esta_en_la_traza_solo_si_se_cumple(id_regla, hechos, meta, prioridad, dispara):
    assert (id_regla in _ids(inferir(hechos, meta, prioridad))) is dispara


def test_cada_regla_tiene_un_caso_que_la_dispara_y_otro_que_no():
    for regla in REGLAS:
        disparos = {caso.values[4] for caso in CASOS_DE_REGLAS if caso.values[0] == regla.id}
        assert disparos == {True, False}, regla.id


# --- Las reglas ----------------------------------------------------------------------------


def test_reglas_ids_orden_y_fases():
    assert [regla.id for regla in REGLAS] == [
        *(f"R{n:02d}" for n in range(1, 12)), "R11b", "R12", "R13", "R13b", "R14", "R15", "R16",
    ]
    assert [regla.id for regla in REGLAS if regla.fase == "derivar"] == ["R03", "R04"]
    for regla in REGLAS:
        assert regla.descripcion.strip() and regla.razon.strip(), regla.id
    assert ALGORITMOS == ALGORITMOS_A + ALGORITMOS_B == (*CINCO, "Hill Climbing", "Genético")
    assert ALGORITMOS_B == ("Hill Climbing", "Genético")


def test_las_condiciones_no_lanzan_con_hechos_incompletos():
    # Las condiciones leen con .get: unos hechos a medias no son una excepción.
    for regla in REGLAS:
        assert regla.condicion({}) in (True, False)


@pytest.mark.parametrize(
    "fase, efecto",
    [
        ("derivar", Efecto(compatibles=("BFS",))),  # derivar solo deriva hechos
        ("concluir", Efecto(recomendados=("Dijkstra",))),  # algoritmo que no existe
        ("deducir", Efecto()),  # fase que no existe
    ],
)
def test_una_regla_mal_formada_se_rechaza(fase, efecto):
    with pytest.raises(ValueError):
        Regla("RX", fase, "algo", lambda hechos: True, efecto, "porque sí")


def test_el_efecto_no_comparte_su_diccionario_de_hechos():
    assert Efecto().hechos == {} and Efecto().hechos is not Efecto().hechos


def test_describir_efecto():
    assert (
        describir_efecto(_regla("R01").efecto)
        == "hechos: experimento = B; compatibles: Hill Climbing, Genético; "
        "recomendados: Hill Climbing, Genético"
    )
    assert describir_efecto(_regla("R03").efecto) == (
        "hechos: heurística disponible = sí, heurística corresponde al objetivo = sí, "
        "heurística admisible = sí"
    )
    assert describir_efecto(_regla("R06").efecto) == "excluidos: UCS, Greedy, A*"
    assert describir_efecto(_regla("R12").efecto) == "recomendados: BFS; advertencia para: BFS"
    assert describir_efecto(Efecto()) == "sin conclusiones"


# --- Estrato de derivación -----------------------------------------------------------------


def test_un_laberinto_deriva_su_heuristica_y_su_costo_uniforme():
    hechos = analizar(cargar_ejemplo("laberinto_clase.json").problema, (0, 0))
    copia = copy.deepcopy(hechos)
    resultado = inferir(hechos, "menor_costo", "garantia")

    assert _ids(resultado)[:2] == ["R03", "R04"]  # primero se deriva, luego se concluye
    assert _ids(resultado).count("R03") == 1 and _ids(resultado).count("R04") == 1
    assert resultado.hechos == copia | {
        "heuristica_disponible": True,
        "heuristica_corresponde_al_objetivo": True,
        "heuristica_admisible": True,
        "costo_uniforme": True,
        "experimento": "A",
        "meta": "menor_costo",
        "prioridad": "garantia",
    }
    assert hechos == copia  # el motor trabaja sobre una copia


@pytest.mark.parametrize(
    "ejemplo, derivadas",
    [
        ("grafo_lista.json", ["R04"]),
        ("arbol_dirigido.json", ["R04"]),
        ("grafo_costos.json", []),
        ("grafo_extendido.json", []),
        ("optimizacion_funcion.json", []),
    ],
)
def test_reglas_derivadas_de_cada_ejemplo(ejemplo, derivadas):
    problema = cargar_ejemplo(ejemplo).problema
    meta = OPCIONES_META[analizar(problema)["tipo"]][-1]
    resultado = inferir(analizar(problema), meta, "garantia")
    assert [i for i in _ids(resultado) if _regla(i).fase == "derivar"] == derivadas
    assert ("costo_uniforme" in resultado.hechos) is bool(derivadas)


def test_una_regla_de_derivar_necesita_aportar_un_hecho_nuevo():
    ya_derivado = SIN_COSTOS | {"costo_uniforme": True}
    assert "R04" not in _ids(inferir(ya_derivado, "menos_pasos", "garantia"))


def _de_prueba(id_regla, fase, condicion=lambda hechos: True, **efecto):
    """Regla inventada para probar el motor sin depender de la tabla de ``REGLAS``."""
    return Regla(
        id_regla, fase, f"descripción {id_regla}", condicion, Efecto(**efecto), f"razón {id_regla}"
    )


def test_derivar_repite_hasta_el_punto_fijo(monkeypatch):
    # X depende de lo que deriva Y, aunque X vaya antes en la lista: hace falta una segunda vuelta.
    monkeypatch.setattr(
        motor,
        "REGLAS",
        [
            _de_prueba("X", "derivar", lambda h: h.get("b") is True, hechos={"c": True}),
            _de_prueba("Y", "derivar", lambda h: h.get("a") is True, hechos={"b": True}),
        ],
    )
    with con_limite(5):
        resultado = inferir(SIN_COSTOS | {"a": True}, "menos_pasos", "garantia")
    assert _ids(resultado) == ["Y", "X"]
    assert resultado.hechos["c"] is True


def test_derivar_dispara_cada_regla_una_vez_aunque_se_contradigan(monkeypatch):
    monkeypatch.setattr(
        motor,
        "REGLAS",
        [
            _de_prueba("P", "derivar", hechos={"z": 1}),
            _de_prueba("Q", "derivar", hechos={"z": 2}),
        ],
    )
    with con_limite(5):  # si una regla pudiera repetirse, el estrato nunca terminaría
        resultado = inferir(SIN_COSTOS, "menos_pasos", "garantia")
    assert _ids(resultado) == ["P", "Q"]
    assert resultado.hechos["z"] == 2


def test_concluir_ve_los_hechos_derivados_aunque_su_regla_vaya_antes(monkeypatch):
    monkeypatch.setattr(
        motor,
        "REGLAS",
        [
            _de_prueba("C", "concluir", lambda h: h.get("b") is True),
            _de_prueba("D", "derivar", hechos={"b": True}),
        ],
    )
    assert _ids(inferir(SIN_COSTOS, "menos_pasos", "garantia")) == ["D", "C"]


def test_las_reglas_de_concluir_no_se_ven_entre_si(monkeypatch):
    # Sus condiciones miran los hechos del estrato de derivar: que R01 y R02 añadan
    # "experimento" no cambia qué otras reglas se cumplen, sea cual sea su orden.
    monkeypatch.setattr(
        motor,
        "REGLAS",
        [
            _de_prueba("A", "concluir", hechos={"x": True}),
            _de_prueba("B", "concluir", lambda h: h.get("x") is True),
        ],
    )
    resultado = inferir(SIN_COSTOS, "menos_pasos", "garantia")
    assert _ids(resultado) == ["A"] and resultado.hechos["x"] is True


# --- Qué pasa cuando las reglas se contradicen ---------------------------------------------


def test_varias_reglas_que_excluyen_al_mismo_algoritmo_unen_sus_razones():
    problema = problema_grafo({"A": {"B": -1}, "B": {}})  # costos negativos y sin heurística
    resultado = inferir(analizar(problema, "B"), "menor_costo", "garantia")
    r06, r09 = _regla("R06").razon, _regla("R09").razon
    assert resultado.excluidos == {"UCS": r06, "Greedy": f"{r06} {r09}", "A*": f"{r06} {r09}"}
    assert list(resultado.excluidos) == ["UCS", "Greedy", "A*"]


def test_un_algoritmo_excluido_pierde_sus_advertencias_pero_quedan_en_la_traza():
    # Hechos incoherentes a propósito: R08 excluye a A* y R14 quiere advertir sobre él.
    hechos = CON_H | OTRO_OBJETIVO | {"heuristica_admisible": False}
    resultado = inferir(hechos, "menos_pasos", "garantia")
    assert "A*" in resultado.excluidos
    assert "A*" not in resultado.advertencias and "A*" not in resultado.compatibles
    assert {"R08", "R14"} <= set(_ids(resultado))


def test_un_algoritmo_excluido_gana_a_las_reglas_que_lo_aceptan(monkeypatch):
    # Con la tabla actual ninguna condición de aceptar coincide con la de excluir al mismo
    # algoritmo; el motor se prueba con reglas inventadas.
    monkeypatch.setattr(
        motor,
        "REGLAS",
        [
            _de_prueba(
                "A", "concluir", compatibles=("UCS", "DFS"), recomendados=("UCS",), advertir=("UCS",)
            ),
            _de_prueba("B", "concluir", excluidos=("UCS",)),
        ],
    )
    resultado = inferir(SIN_COSTOS, "menos_pasos", "garantia")
    assert resultado.compatibles == ["DFS"] and resultado.recomendados == []
    assert resultado.excluidos == {"UCS": "razón B"} and resultado.advertencias == {}
    assert _ids(resultado) == ["A", "B"]


def test_un_algoritmo_excluido_no_se_recomienda_aunque_una_regla_lo_pida():
    hechos = CON_COSTOS | NEGATIVOS  # R11 recomienda UCS, R06 lo excluye
    resultado = inferir(hechos, "menor_costo", "garantia")
    assert {"R11", "R06"} <= set(_ids(resultado))
    assert "UCS" in resultado.excluidos and resultado.recomendados == []


def test_un_algoritmo_que_ninguna_regla_nombra_no_aparece_en_ninguna_lista():
    hechos = CON_COSTOS | {"costos_no_negativos": None}  # R11 pide UCS, nadie lo hace compatible
    resultado = inferir(hechos, "menor_costo", "garantia")
    assert "R11" in _ids(resultado)
    assert resultado.compatibles == ["BFS", "DFS"] and resultado.recomendados == []
    assert "UCS" not in resultado.excluidos and "UCS" not in resultado.advertencias


# --- Invariantes sobre todos los ejemplos --------------------------------------------------


def _en_orden_canonico(algoritmos):
    """Cierto si ``algoritmos`` sigue el orden de ``ALGORITMOS`` y no repite ninguno."""
    return algoritmos == [a for a in ALGORITMOS if a in algoritmos]


def _revisar(hechos, meta, prioridad):
    copia = copy.deepcopy(hechos)
    resultado = inferir(hechos, meta, prioridad)
    assert hechos == copia, "el motor modificó los hechos del llamante"
    assert resultado == inferir(hechos, meta, prioridad), "no es determinista"

    permitidos = set(
        ALGORITMOS_B if hechos["tipo"] in ("optimizacion", "paisaje") else ALGORITMOS_A
    )
    assert _en_orden_canonico(resultado.compatibles)
    assert _en_orden_canonico(resultado.recomendados)
    assert _en_orden_canonico(list(resultado.excluidos))
    assert _en_orden_canonico(list(resultado.advertencias))
    assert set(resultado.compatibles) | set(resultado.excluidos) <= permitidos
    assert not set(resultado.compatibles) & set(resultado.excluidos)
    assert set(resultado.recomendados) <= set(resultado.compatibles)
    assert not set(resultado.advertencias) & set(resultado.excluidos)
    assert all(resultado.advertencias.values()) and all(resultado.excluidos.values())

    assert len(set(_ids(resultado))) == len(resultado.traza)  # cada regla, a lo sumo una vez
    for traza in resultado.traza:
        regla = _regla(traza.regla_id)
        assert traza == Traza(
            regla.id, regla.descripcion, describir_efecto(regla.efecto), regla.razon
        )
        assert traza.razon.strip()
    fases = [_regla(i).fase for i in _ids(resultado)]
    assert fases == sorted(fases, key=["derivar", "concluir"].index)  # primero se deriva

    assert resultado.hechos["meta"] == meta and resultado.hechos["prioridad"] == prioridad
    assert resultado.hechos is not hechos
    # Solo una ruta cualquiera sin prisa se queda sin recomendación, y evaluar la heurística sin
    # una h(n) que sirva (Greedy y A* no son compatibles).
    if meta == "evaluar_heuristica":
        esperado = {"Greedy", "A*"} <= set(resultado.compatibles)
    else:
        esperado = meta != "ruta_cualquiera" or prioridad == "velocidad"
    assert bool(resultado.recomendados) == esperado


@pytest.mark.parametrize("ejemplo", EJEMPLOS)
def test_invariantes_con_cada_objetivo_meta_y_prioridad(ejemplo):
    problema = cargar_ejemplo(ejemplo).problema
    for objetivo in objetivos_validos(problema):
        hechos = analizar(problema, objetivo)
        for meta in OPCIONES_META[hechos["tipo"]]:
            for prioridad in PRIORIDADES:
                _revisar(hechos, meta, prioridad)


# --- Entradas inválidas --------------------------------------------------------------------


@pytest.mark.parametrize(
    "ejemplo, meta",
    [
        ("grafo_lista.json", "optimizar"),
        ("grafo_lista.json", "mejor"),
        ("laberinto_notas.json", "optimizar"),
        ("optimizacion_funcion.json", "menor_costo"),
    ],
)
def test_meta_que_no_es_de_ese_tipo_de_problema(ejemplo, meta):
    hechos = analizar(cargar_ejemplo(ejemplo).problema)
    with pytest.raises(ValueError) as error:
        inferir(hechos, meta, "velocidad")
    for opcion in OPCIONES_META[hechos["tipo"]]:
        assert opcion in str(error.value)


@pytest.mark.parametrize("prioridad", ["rapidez", "", None])
def test_prioridad_desconocida(prioridad):
    with pytest.raises(ValueError) as error:
        inferir(SIN_COSTOS, "menos_pasos", prioridad)
    assert "velocidad" in str(error.value) and "garantia" in str(error.value)


@pytest.mark.parametrize("hechos", [{}, {"tipo": "ciclo"}])
def test_tipo_de_problema_desconocido(hechos):
    with pytest.raises(ValueError, match="grafo"):
        inferir(hechos, "menos_pasos", "velocidad")


# --- Exportador ----------------------------------------------------------------------------

ENCABEZADO = "| Id | Fase | Condición | Conclusión | Razón |"


def _filas_de_la_tabla(texto):
    return [linea for linea in texto.splitlines() if linea.startswith("|")]


def _celdas(fila):
    """Celdas de una fila de la tabla (el ``|`` escapado como ``\\|`` no separa celdas)."""
    return re.split(r"(?<!\\)\|", fila)[1:-1]


def test_las_razones_que_ve_el_estudiante_dicen_solo_lo_que_es_cierto():
    # R04 vale también para un laberinto, que no tiene aristas: se mueve de celda en celda.
    assert "aristas" not in _regla("R04").razon
    # En un laberinto la h(n) no viene del archivo: la deriva R03 (R07 se aplica igual).
    assert "del archivo" not in _regla("R07").razon
    assert "h(n) disponible" in _regla("R07").razon
    # R06 no inventa que Greedy exija costos >= 0 (con costos negativos corre igual y termina):
    # dice qué se exige a UCS y A*, que Greedy no lo exige y que lo excluye una decisión de
    # diseño de la aplicación, sin atribuirle una causa matemática (como la admisibilidad de
    # h(n), que Greedy nunca usa).
    r06 = _regla("R06").razon
    assert "UCS (Dijkstra) y A* exigen costos ≥ 0" in r06
    assert "Greedy no lo exige y termina igual" in r06
    assert "la aplicación también lo excluye con costos negativos por decisión de diseño" in r06
    assert "admisible" not in r06 and "comprobar" not in r06 and "porque" not in r06
    assert "tampoco se usa" not in r06


def test_exportar():
    texto = exportar_base_conocimientos()
    assert ENCABEZADO in texto
    for regla in REGLAS:
        assert f"| {regla.id} |" in texto
    for id_regla in [f"R{n:02d}" for n in range(1, 16)] + ["R11b", "R13b"]:
        assert f"| {id_regla} |" in texto


def test_la_tabla_exportada_tiene_una_fila_por_regla_y_todas_las_filas_del_mismo_ancho():
    filas = _filas_de_la_tabla(exportar_base_conocimientos())
    assert filas[0] == ENCABEZADO
    assert re.fullmatch(r"\|(-+\|){5}", filas[1].replace(" ", ""))
    assert [_celdas(fila)[0].strip() for fila in filas[2:]] == [regla.id for regla in REGLAS]
    assert {len(_celdas(fila)) for fila in filas} == {5}


def test_la_conclusion_exportada_es_la_misma_que_la_de_la_traza():
    texto = exportar_base_conocimientos()
    resultado = _inferir("laberinto_clase.json", (0, 0), "menor_costo")
    assert resultado.traza
    for traza in resultado.traza:
        assert f"| {traza.conclusion} |" in texto


def test_el_exportador_no_rompe_la_tabla_con_barras_ni_saltos_de_linea(monkeypatch):
    regla = Regla("RX", "concluir", "a | b", lambda h: True, Efecto(), "uno\ndos | tres")
    monkeypatch.setattr(exportar, "REGLAS", [regla])
    filas = _filas_de_la_tabla(exportar_base_conocimientos())
    assert len(filas) == 3 and {len(_celdas(fila)) for fila in filas} == {5}
    assert "a \\| b" in filas[2] and "uno dos \\| tres" in filas[2]


def test_cli_con_ruta_escribe_el_documento_en_utf8(tmp_path, capsys):
    ruta = tmp_path / "base.md"
    assert main([str(ruta)]) == 0
    contenido = ruta.read_bytes()
    assert contenido.decode("utf-8") == exportar_base_conocimientos()
    assert "Condición".encode("utf-8") in contenido
    salida = capsys.readouterr()
    assert str(ruta) in salida.out and len(salida.out.splitlines()) == 1 and salida.err == ""


def test_cli_sin_ruta_imprime_el_documento(capsys):
    assert main([]) == 0
    assert capsys.readouterr().out.rstrip("\n") == exportar_base_conocimientos().rstrip("\n")


def test_cli_con_una_ruta_que_no_se_puede_escribir_avisa_sin_traceback(tmp_path, capsys):
    for ruta in (tmp_path / "no_existe" / "base.md", tmp_path):  # carpeta inexistente; una carpeta
        assert main([str(ruta)]) == 1
        salida = capsys.readouterr()
        assert salida.out == "" and "No se pudo escribir" in salida.err
        assert "Traceback" not in salida.err and len(salida.err.splitlines()) == 1


def test_cli_explica_el_uso_con_ayuda_o_demasiados_argumentos(capsys):
    assert main(["--help"]) == 0
    assert "Uso:" in capsys.readouterr().out
    assert main(["uno.md", "dos.md"]) == 2
    assert "Uso:" in capsys.readouterr().err


def test_como_modulo_imprime_el_documento_sin_avisos():
    ejecucion = subprocess.run(
        [sys.executable, "-W", "error", "-m", "integradora.experto.exportar"],
        cwd=RAIZ,
        capture_output=True,
        encoding="utf-8",
    )
    assert ejecucion.returncode == 0 and ejecucion.stderr == ""
    assert ejecucion.stdout.rstrip("\n") == exportar_base_conocimientos().rstrip("\n")


# --- Paisaje discreto y la meta "evaluar la heurística" (manual §4.5 y §9) ------------------


def test_un_paisaje_se_optimiza_con_hill_climbing_y_el_genetico():
    hechos = analizar(cargar_ejemplo("optimizacion_paisaje.json").problema)
    resultado = inferir(hechos, "optimizar", "garantia")
    assert resultado.hechos["tipo"] == "paisaje" and resultado.hechos["experimento"] == "B"
    assert resultado.compatibles == resultado.recomendados == ["Hill Climbing", "Genético"]
    assert resultado.excluidos == {} and resultado.advertencias == {}
    assert _ids(resultado) == ["R01"]


def test_evaluar_la_heuristica_recomienda_greedy_y_a_estrella():
    resultado = _inferir("grafo_extendido.json", "H", "evaluar_heuristica")
    assert resultado.recomendados == ["Greedy", "A*"]
    assert "R16" in _ids(resultado)
    assert resultado.compatibles == CINCO


def test_evaluar_la_heuristica_en_un_laberinto_usa_la_distancia_derivada():
    resultado = _inferir("laberinto_clase.json", (9, 11), "evaluar_heuristica")
    assert resultado.recomendados == ["Greedy", "A*"] and "R03" in _ids(resultado)


def test_evaluar_la_heuristica_sin_h_no_recomienda_nada_y_explica_por_que():
    resultado = _inferir("grafo_costos.json", "H", "evaluar_heuristica")
    assert resultado.recomendados == []
    assert set(resultado.excluidos) == {"Greedy", "A*"} and "R16" not in _ids(resultado)
    assert "heurística" in resultado.excluidos["A*"]


def test_evaluar_una_heuristica_que_sobreestima_advierte_sobre_a_estrella():
    problema = cargar_ejemplo("grafo_extendido.json").problema
    problema.heuristica.valores["A"] = 10.0  # la distancia real de A a H es 9
    resultado = inferir(analizar(problema, "H"), "evaluar_heuristica", "garantia")
    assert resultado.recomendados == ["Greedy", "A*"]
    assert "R14" in _ids(resultado) and "A*" in resultado.advertencias


def test_el_laberinto_de_8_movimientos_con_diagonal_distinta_tiene_costos():
    hechos = analizar(cargar_ejemplo("laberinto_8_movimientos.json").problema, (4, 4))
    resultado = inferir(hechos, "menor_costo", "garantia")
    assert resultado.hechos["ponderado"] is True and "costo_uniforme" not in resultado.hechos
    assert resultado.recomendados == ["UCS", "A*"] and "BFS" in resultado.advertencias

