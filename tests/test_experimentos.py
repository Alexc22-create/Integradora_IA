"""Pruebas de los experimentos que propone el sistema experto (hipótesis, contrastes y descartes)."""
import dataclasses

import pytest

from integradora.datos.cargador import cargar_ejemplo
from integradora.experto.exportar import exportar_base_conocimientos
from integradora.experto.experimentos import (
    CATALOGO_EXPERIMENTOS,
    Experimento,
    proponer_experimento,
)
from integradora.experto.hechos import OPCIONES_META, analizar
from integradora.experto.motor import PRIORIDADES, inferir
from integradora.experto.reglas import REGLAS
from tests.utiles import ejemplos_validos, objetivos_validos


def _proponer(ejemplo, objetivo, meta, prioridad="garantia", *, nombre_objetivo=None):
    """El experimento para un archivo de ``ejemplos_json/``, como lo pedirá la interfaz."""
    hechos = analizar(cargar_ejemplo(ejemplo).problema, objetivo)
    return proponer_experimento(inferir(hechos, meta, prioridad), nombre_objetivo)


def _por_id(id_experimento):
    return next(e for e in CATALOGO_EXPERIMENTOS if e.id == id_experimento)


def _es_texto(valor):
    return isinstance(valor, str) and bool(valor.strip())


def _revisar_forma(experimento):
    assert isinstance(experimento, Experimento)
    for campo in ("id", "titulo", "pregunta", "hipotesis", "principal"):
        assert _es_texto(getattr(experimento, campo)), campo
    for campo in ("contrastes", "alternativas", "metricas", "condiciones", "reglas",
                  "datos_requeridos"):
        assert isinstance(getattr(experimento, campo), tuple), campo
    assert experimento.metricas and experimento.condiciones
    assert isinstance(experimento.descartados, dict)
    assert experimento.principal not in experimento.contrastes
    ids_de_reglas = {regla.id for regla in REGLAS}
    assert set(experimento.reglas) <= ids_de_reglas


# --- el catálogo --------------------------------------------------------------------------


def test_catalogo_tiene_al_menos_tres():
    assert len(CATALOGO_EXPERIMENTOS) >= 3
    assert [e.id for e in CATALOGO_EXPERIMENTOS] == ["E1", "E2", "E3", "E4", "E5"]
    assert len({e.titulo for e in CATALOGO_EXPERIMENTOS}) == len(CATALOGO_EXPERIMENTOS)
    for experimento in CATALOGO_EXPERIMENTOS:
        _revisar_forma(experimento)


def test_hill_climbing_solo_aparece_en_el_experimento_de_optimizacion():
    # El manual pide Hill Climbing para optimización; los experimentos de rutas no lo usan.
    for experimento in CATALOGO_EXPERIMENTOS:
        todo = " ".join([experimento.titulo, experimento.pregunta, experimento.hipotesis,
                         experimento.principal, *experimento.contrastes, *experimento.alternativas])
        assert ("Hill" in todo) == (experimento.id == "E5"), experimento.id


# --- un caso por experimento ---------------------------------------------------------------


def test_e1_bfs_vs_dfs():
    e = _proponer("grafo_lista.json", "H", "menos_pasos")
    assert e.id == "E1" and e.principal == "BFS" and e.contrastes == ("DFS",)
    assert "R10" in e.reglas and _es_texto(e.hipotesis)
    assert "orden de expansión" in e.metricas and "nodos expandidos" in e.metricas
    # Con prisa y sin heurística la recomendada es DFS: pasa a ser la principal.
    e = _proponer("grafo_lista.json", "H", "ruta_cualquiera", "velocidad")
    assert e.id == "E1" and e.principal == "DFS" and e.contrastes == ("BFS",) and "R13" in e.reglas
    # Un laberinto sin costos también.
    assert _proponer("laberinto_clase.json", (9, 11), "menor_costo").id == "E1"


def test_e2_ucs_vs_bfs_dfs():
    e = _proponer("grafo_costos.json", "H", "menor_costo", nombre_objetivo="H")
    assert e.id == "E2" and e.principal == "UCS" and e.contrastes == ("BFS", "DFS")
    assert {"R11", "R15"} <= set(e.reglas)
    assert "ignora" in e.hipotesis  # el efecto de ignorar los pesos
    assert _proponer("grafo_costos.json", "H", "menos_pasos").id == "E2"


def test_e3_astar_vs_ucs_y_greedy():
    e = _proponer("grafo_extendido.json", "H", "menor_costo", nombre_objetivo="H")
    assert e.id == "E3" and e.principal == "A*" and e.contrastes == ("UCS", "Greedy")
    assert "R11b" in e.reglas and e.descartados == {} and e.datos_requeridos == ()
    # Evaluar la heurística lleva al mismo experimento; en un laberinto también.
    assert _proponer("grafo_extendido.json", "H", "evaluar_heuristica").id == "E3"
    laberinto = _proponer("laberinto_clase.json", (9, 11), "evaluar_heuristica")
    assert laberinto.id == "E3" and laberinto.principal == "A*"


def test_e3_con_una_heuristica_que_sobreestima_lo_dice_en_la_hipotesis():
    problema = cargar_ejemplo("grafo_extendido.json").problema
    problema.heuristica.valores["A"] = 10.0  # la distancia real de A a H es 9
    inferencia = inferir(analizar(problema, "H"), "evaluar_heuristica", "garantia")
    e = proponer_experimento(inferencia, "H")
    assert e.id == "E3" and "no es admisible" in e.hipotesis and "R14" in e.reglas


def test_e4_greedy_vs_astar():
    e = _proponer("grafo_extendido.json", "H", "ruta_cualquiera", "velocidad")
    assert e.id == "E4" and e.principal == "Greedy" and e.contrastes == ("A*",)
    assert "R13b" in e.reglas and _es_texto(e.hipotesis)


@pytest.mark.parametrize("ejemplo", ["optimizacion_funcion.json", "optimizacion_paisaje.json"])
def test_e5_hill_climbing_contra_genetico_en_n_corridas(ejemplo):
    e = _proponer(ejemplo, None, "optimizar")
    assert e.id == "E5" and e.principal == "Hill Climbing" and e.contrastes == ("Genético",)
    assert "R01" in e.reglas and e.descartados == {} and e.datos_requeridos == ()
    assert any("corridas" in condicion for condicion in e.condiciones)
    assert any("desviación" in metrica for metrica in e.metricas)


# --- descartes: lo que haría falta ---------------------------------------------------------


def test_descartes_con_datos_requeridos():
    # E3 sin heurística no se propone: la alternativa dice qué falta y los datos que lo arreglan.
    e = _proponer("grafo_costos.json", "H", "evaluar_heuristica", nombre_objetivo="H")
    assert e.id == "E2" and e.principal == "UCS"
    assert e.descartados["A*"] == "falta h(n) para el objetivo H"
    assert e.descartados["Greedy"] == "falta h(n) para el objetivo H"
    assert e.datos_requeridos == ("h(n) para el objetivo H",)
    # Sin dar el nombre del objetivo, el texto sigue siendo claro.
    sin_nombre = _proponer("grafo_costos.json", "H", "evaluar_heuristica")
    assert sin_nombre.descartados["A*"] == "falta h(n) para el objetivo elegido"


def test_descarte_porque_la_h_es_de_otro_objetivo():
    e = _proponer("grafo_extendido.json", "G", "menor_costo", nombre_objetivo="G")
    assert e.id == "E2"
    assert "otro objetivo" in e.descartados["A*"] and "G" in e.descartados["A*"]
    assert e.datos_requeridos == ("h(n) definida para el objetivo G",)


def test_descarte_porque_hay_costos_negativos():
    problema = cargar_ejemplo("grafo_costos.json").problema
    problema.adyacencia["A"]["B"] = -1.0
    e = proponer_experimento(inferir(analizar(problema, "H"), "menor_costo", "garantia"), "H")
    assert e.id == "E1" and e.principal == "BFS"  # UCS no es compatible
    assert "UCS" in e.descartados and "negativ" in e.descartados["UCS"]


def test_sin_objetivo_elegido_no_se_sabe_si_la_h_sirve():
    e = _proponer("grafo_extendido.json", None, "evaluar_heuristica")
    assert e.id == "E2"
    assert "objetivo" in e.descartados["A*"]
    assert e.datos_requeridos == ("el objetivo elegido",)


# --- invariantes ---------------------------------------------------------------------------


@pytest.mark.parametrize("ejemplo", ejemplos_validos())
def test_nunca_propone_algoritmo_excluido(ejemplo):
    problema = cargar_ejemplo(ejemplo).problema
    for objetivo in objetivos_validos(problema):
        hechos = analizar(problema, objetivo)
        for meta in OPCIONES_META[hechos["tipo"]]:
            for prioridad in PRIORIDADES:
                inferencia = inferir(hechos, meta, prioridad)
                e = proponer_experimento(inferencia, str(objetivo))
                assert e is not None, (ejemplo, objetivo, meta, prioridad)
                _revisar_forma(e)
                elegidos = {e.principal, *e.contrastes, *e.alternativas}
                assert elegidos <= set(inferencia.compatibles)
                assert not elegidos & set(inferencia.excluidos)
                assert not set(e.descartados) & elegidos
                assert e.reglas == tuple(i for i in e.reglas if i in {t.regla_id for t in inferencia.traza})
                if e.descartados:  # todo descarte tiene su razón, y los datos que faltan
                    assert all(_es_texto(razon) for razon in e.descartados.values())


def test_las_alternativas_son_compatibles_que_no_entran_al_experimento():
    e = _proponer("grafo_extendido.json", "H", "menor_costo")
    assert e.id == "E3" and e.alternativas == ("BFS", "DFS")
    e = _proponer("grafo_lista.json", "H", "menos_pasos")
    assert e.alternativas == ("UCS",)


def test_meta_invalida_lanza():
    inferencia = inferir(analizar(cargar_ejemplo("grafo_lista.json").problema), "menor_costo", "garantia")
    malos = dataclasses.replace(inferencia, hechos={**inferencia.hechos, "meta": "optimizar"})
    with pytest.raises(ValueError, match="meta"):
        proponer_experimento(malos)
    sin_tipo = dataclasses.replace(inferencia, hechos={**inferencia.hechos, "tipo": "mapa"})
    with pytest.raises(ValueError, match="tipo"):
        proponer_experimento(sin_tipo)


def test_proponer_no_modifica_la_inferencia_ni_el_catalogo():
    hechos = analizar(cargar_ejemplo("grafo_costos.json").problema, "H")
    inferencia = inferir(hechos, "menor_costo", "garantia")
    antes = (dict(inferencia.hechos), list(inferencia.compatibles), dict(inferencia.excluidos))
    catalogo = list(CATALOGO_EXPERIMENTOS)
    primero = proponer_experimento(inferencia, "H")
    segundo = proponer_experimento(inferencia, "H")
    assert primero == segundo and primero is not segundo
    assert (dict(inferencia.hechos), list(inferencia.compatibles), dict(inferencia.excluidos)) == antes
    assert list(CATALOGO_EXPERIMENTOS) == catalogo
    # Escribir en lo que devuelve no toca el catálogo.
    primero.descartados["X"] = "prueba"
    assert "X" not in _por_id("E2").descartados and "X" not in proponer_experimento(inferencia, "H").descartados


# --- exportación ---------------------------------------------------------------------------


def test_exportar_incluye_experimentos():
    documento = exportar_base_conocimientos()
    assert "## Experimentos" in documento
    for experimento in CATALOGO_EXPERIMENTOS:
        assert experimento.titulo in documento and f"**{experimento.id}**" in documento
        assert experimento.pregunta in documento
    assert "Hill Climbing" in documento  # el E5 y la regla R01
    # Las reglas siguen en el documento.
    assert "| R16 |" in documento and "| R01 |" in documento
