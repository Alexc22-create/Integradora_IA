"""Los archivos de ``ejemplos_json/``: cubren los casos de prueba del manual (§10)."""
from pathlib import Path

import networkx as nx
import pytest

from integradora.busqueda import ALGORITMOS
from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import NOTA_SIN_RUTA
from integradora.datos import cargador
from integradora.datos.cargador import cargar_ejemplo, listar_ejemplos
from integradora.datos.modelos import ProblemaGrafo, ProblemaLaberinto, ProblemaPaisaje
from tests.test_app import elegir_archivo, errores_de, nueva_app
from tests.utiles import extremos_validos

CARPETA = Path(__file__).resolve().parents[1] / "ejemplos_json"

# Caso del manual §10 → archivo que lo cubre.
CASOS_DEL_MANUAL = {
    "Grafo sin costos, no dirigido": "grafo_lista.json",
    "Grafo ponderado": "grafo_costos.json",
    "Grafo dirigido con ciclo": "grafo_dirigido_ciclo.json",
    "Laberinto con salida": "laberinto_con_salida.json",
    "Laberinto sin salida": "laberinto_sin_salida.json",
    "Grafo con heurística para un destino": "heuristica_manual.json",
    "Optimización de un paisaje discreto": "optimizacion_paisaje.json",
    "Optimización de una función": "optimizacion_funcion.json",
    "Archivo defectuoso o objetivo inexistente": "objetivo_inexistente.json",
}
INVALIDOS = [
    "invalido_sintaxis.json",
    "invalido_nodo_inexistente.json",
    "invalido_laberinto_irregular.json",
    "invalido_costo_texto.json",
    "invalido_paisaje_longitud.json",
]


def correr(nombre: str, ejemplo: str, inicio=None, objetivo=None):
    problema = cargar_ejemplo(ejemplo).problema
    por_defecto = extremos_validos(problema)
    return ALGORITMOS[nombre].funcion(
        crear_espacio(problema), inicio or por_defecto[0], objetivo or por_defecto[1]
    )


def test_la_carpeta_de_ejemplos_se_llama_ejemplos_json():
    assert cargador._CARPETA_EJEMPLOS == CARPETA
    assert CARPETA.is_dir()
    assert not (CARPETA.parent / "ejemplos").exists()


@pytest.mark.parametrize("caso, archivo", CASOS_DEL_MANUAL.items())
def test_cada_caso_del_manual_tiene_su_archivo_valido(caso, archivo):
    assert archivo in listar_ejemplos(), caso
    carga = cargar_ejemplo(archivo)
    assert carga.ok and carga.problema is not None, caso


def test_grafo_sin_costos_no_dirigido_admite_bfs_dfs_y_ucs_con_costos_unitarios():
    problema = cargar_ejemplo("grafo_lista.json").problema
    assert isinstance(problema, ProblemaGrafo)
    assert problema.dirigido is False and problema.ponderado is False
    for nombre in ("BFS", "DFS", "UCS"):
        res = correr(nombre, "grafo_lista.json", "A", "H")
        assert res.encontrada, nombre
    ucs = correr("UCS", "grafo_lista.json", "A", "H")
    assert ucs.costo == len(ucs.ruta) - 1  # costos unitarios: costo igual a pasos


def test_grafo_ponderado_distingue_el_costo_de_la_longitud_del_camino():
    problema = cargar_ejemplo("grafo_costos.json").problema
    assert problema.ponderado is True
    ucs = correr("UCS", "grafo_costos.json", "A", "H")
    assert ucs.encontrada and ucs.costo != len(ucs.ruta) - 1


def test_grafo_dirigido_con_ciclo_respeta_direcciones_y_no_se_cicla():
    archivo = "grafo_dirigido_ciclo.json"
    problema = cargar_ejemplo(archivo).problema
    assert problema.dirigido is True
    digrafo = nx.DiGraph(
        (origen, destino) for origen, vecinos in problema.adyacencia.items() for destino in vecinos
    )
    assert not nx.is_directed_acyclic_graph(digrafo)  # de verdad hay un ciclo
    for nombre in ("BFS", "DFS", "UCS"):  # terminan, y ninguno expande un nodo dos veces
        res = correr(nombre, archivo)
        assert res.encontrada, nombre
        assert len(res.orden_expansion) == len(set(res.orden_expansion)), nombre
    # Las direcciones se respetan: del objetivo no se puede volver al inicio.
    inicio, objetivo = extremos_validos(problema)
    vuelta = correr("BFS", archivo, objetivo, inicio)
    assert vuelta.encontrada is False and NOTA_SIN_RUTA in vuelta.notas


def test_laberinto_con_salida_encuentra_la_ruta():
    problema = cargar_ejemplo("laberinto_con_salida.json").problema
    assert isinstance(problema, ProblemaLaberinto)
    for nombre in ("BFS", "DFS", "UCS"):
        res = correr(nombre, "laberinto_con_salida.json")
        assert res.encontrada and res.ruta[0] == problema.inicio and res.ruta[-1] == problema.objetivo


def test_laberinto_sin_salida_reporta_que_no_hay_solucion():
    for nombre in ("BFS", "DFS", "UCS"):
        res = correr(nombre, "laberinto_sin_salida.json")
        assert res.encontrada is False and NOTA_SIN_RUTA in res.notas, nombre


def test_heuristica_para_un_destino_solo_vale_para_ese_destino():
    problema = cargar_ejemplo("heuristica_manual.json").problema
    espacio = crear_espacio(problema)
    assert espacio.tiene_heuristica("C") and not espacio.tiene_heuristica("A")
    for nombre in ("Greedy", "A*"):
        assert correr(nombre, "heuristica_manual.json", "A", "C").encontrada, nombre


def test_el_paisaje_del_manual_es_un_paisaje_discreto():
    assert isinstance(cargar_ejemplo("optimizacion_paisaje.json").problema, ProblemaPaisaje)


@pytest.mark.parametrize("archivo", INVALIDOS)
def test_cada_invalido_dice_que_corregir(archivo):
    assert archivo in listar_ejemplos()
    carga = cargar_ejemplo(archivo)
    assert carga.ok is False and carga.problema is None
    errores = [i for i in carga.incidencias if i.severidad == "error"]
    assert errores, archivo
    for error in errores:
        assert len(error.mensaje) > 20 and error.sugerencia, archivo  # qué pasó y cómo arreglarlo
        assert "Traceback" not in error.mensaje + error.sugerencia


@pytest.mark.parametrize("archivo", INVALIDOS)
def test_un_invalido_en_la_app_muestra_el_error_sin_traceback(archivo):
    at = nueva_app()
    elegir_archivo(at, archivo)
    assert not at.exception
    assert errores_de(at) and all("Traceback" not in e for e in errores_de(at))
    assert len(at.dataframe) == 0 and len(at.tabs) == 0


def test_un_objetivo_que_no_es_nodo_se_avisa_en_la_app_y_no_se_ejecuta_a_ciegas():
    at = nueva_app()
    elegir_archivo(at, "objetivo_inexistente.json")
    assert not at.exception
    avisos = [aviso.value for aviso in at.warning]
    assert any("objetivo" in a and "Z" in a and "no existe en el grafo" in a for a in avisos), avisos
    assert at.selectbox(key="objetivo::objetivo_inexistente.json").value is None  # hay que elegir uno
    assert len(at.dataframe) == 0 and len(at.tabs) == 0  # nada se ejecuta sin un objetivo válido


def test_todo_archivo_de_ejemplos_json_aparece_en_el_leeme():
    leeme = (CARPETA / "LEEME.md").read_text(encoding="utf-8")
    faltan = [nombre for nombre in listar_ejemplos() if nombre not in leeme]
    assert faltan == []
    for caso in CASOS_DEL_MANUAL:
        assert caso in leeme, caso  # el LEEME dice qué caso del manual cubre cada uno


def test_el_leeme_no_nombra_archivos_que_no_existen():
    import re

    leeme = (CARPETA / "LEEME.md").read_text(encoding="utf-8")
    nombrados = set(re.findall(r"`([A-Za-z0-9_]+\.json)`", leeme))
    assert nombrados <= set(listar_ejemplos())
