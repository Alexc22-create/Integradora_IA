"""Pruebas de BFS (búsqueda en amplitud) y del registro de algoritmos."""
import dataclasses
import json
import random
from pathlib import Path

import networkx as nx
import pytest

from integradora.busqueda import ALGORITMOS, Algoritmo
from integradora.busqueda.bfs import bfs
from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import PREFIJO_TOPE_DE_PASOS, pasos_a_dataframe
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import ProblemaGrafo, ProblemaLaberinto
from tests.referencia_clase import bfs_clase
from tests.utiles import espacio_de_ejemplo as _espacio
from tests.utiles import espacio_grafo as _espacio_grafo

EJEMPLOS = Path(__file__).resolve().parent.parent / "ejemplos_json"

COLUMNAS_BFS = [
    "Paso",
    "Frontera antes",
    "Nodo extraído",
    "Padre",
    "Vecinos",
    "Agregados",
    "Frontera después",
    "Visitados",
]
NOTA_COSTOS = "BFS minimiza pasos, no costo"
NOTA_SIN_RUTA = "No existe ruta del inicio al objetivo"


def test_golden_grafo_clase():
    res = bfs(_espacio("grafo_lista.json"), "A", "H")
    assert res.algoritmo == "BFS"
    assert res.encontrada is True
    assert res.ruta == ["A", "B", "E", "H"]
    assert res.orden_expansion == ["A", "B", "C", "D", "E", "F", "G", "H"]
    assert res.expansiones == 8
    assert res.generados == 8
    assert res.costo == 3.0
    assert res.tiempo_s is None


def test_tabla():
    esp = _espacio("grafo_lista.json")
    tabla, truncada = pasos_a_dataframe(bfs(esp, "A", "H"), esp)
    assert truncada is False
    assert list(tabla.columns) == COLUMNAS_BFS
    primera = tabla.iloc[0]
    assert primera["Frontera antes"] == "[A]"
    assert primera["Nodo extraído"] == "A"
    assert primera["Agregados"] == "[B, C]"
    assert len(tabla) == 8


def test_pasos_del_grafo_de_clase():
    res = bfs(_espacio("grafo_lista.json"), "A", "H")
    primero, segundo = res.pasos[0], res.pasos[1]
    # Iteraciones numeradas desde 0, como en el notebook de clase.
    assert [paso.iteracion for paso in res.pasos] == list(range(8))
    assert primero.frontera_antes == ["A"]
    assert primero.actual == "A"
    assert primero.vecinos == ["B", "C"]
    assert primero.agregados == ["B", "C"]
    assert primero.frontera_despues == ["B", "C"]
    assert primero.visitados == ["A", "B", "C"]
    # A ya estaba visitado: es vecino de B pero no se agrega.
    assert segundo.frontera_antes == ["B", "C"]
    assert segundo.vecinos == ["A", "D", "E"]
    assert segundo.agregados == ["D", "E"]
    assert segundo.frontera_despues == ["C", "D", "E"]
    assert segundo.visitados == ["A", "B", "C", "D", "E"]


def test_visitados_en_orden_de_entrada():
    # El notebook imprime los visitados ordenados; la tabla los da en el orden en que
    # entraron a la fila (aquí B, A, D, E no es el orden alfabético).
    res = bfs(_espacio("grafo_lista.json"), "B", "G")
    assert res.pasos[0].visitados == ["B", "A", "D", "E"]
    assert res.pasos[1].visitados == ["B", "A", "D", "E", "C"]


def test_fila_del_objetivo_no_expande():
    res = bfs(_espacio("grafo_lista.json"), "A", "H")
    ultimo = res.pasos[-1]
    assert ultimo.actual == "H"
    assert ultimo.frontera_antes == ["H"]
    assert ultimo.vecinos == []
    assert ultimo.agregados == []
    assert ultimo.frontera_despues == []
    assert ultimo.visitados == ["A", "B", "C", "D", "E", "F", "G", "H"]


def test_golden_laberinto_notas():
    esp = _espacio("laberinto_notas.json")
    res = bfs(esp, (0, 0), (3, 3))
    assert res.encontrada is True
    assert len(res.ruta) - 1 == 6
    assert res.expansiones == 10
    assert res.ruta[:3] == [(0, 0), (0, 1), (1, 1)]
    assert res.ruta[-1] == (3, 3)
    assert res.costo == 6.0
    # Los estados de los pasos son celdas "en crudo"; la tabla las muestra como texto.
    assert res.pasos[0].actual == (0, 0)
    assert res.pasos[0].agregados == [(0, 1)]
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla.iloc[0]["Nodo extraído"] == "(0, 0)"
    assert tabla.iloc[0]["Agregados"] == "[(0, 1)]"


def test_golden_laberinto_clase():
    problema = cargar_ejemplo("laberinto_clase.json").problema
    res = bfs(crear_espacio(problema), problema.inicio, problema.objetivo)
    assert res.encontrada is True
    assert len(res.ruta) - 1 == 26
    assert res.expansiones == 35
    assert res.ruta[:4] == [(0, 0), (0, 1), (0, 2), (0, 3)]
    assert res.ruta[-1] == (9, 11)


def test_ignora_costos_y_lo_dice():
    res = bfs(_espacio("grafo_costos.json"), "A", "H")
    assert res.ruta == ["A", "B", "E", "H"]
    assert res.costo == 14.0
    assert NOTA_COSTOS in res.notas


def test_sin_nota_de_costos_si_no_es_ponderado():
    res = bfs(_espacio("grafo_lista.json"), "A", "H")
    assert res.notas == []
    res = bfs(_espacio("laberinto_notas.json"), (0, 0), (3, 3))
    assert res.notas == []


def test_sin_registrar():
    esp = _espacio("grafo_lista.json")
    con_pasos = bfs(esp, "A", "H")
    sin_pasos = bfs(esp, "A", "H", registrar=False)
    assert con_pasos.pasos != []
    assert sin_pasos.pasos == []
    assert dataclasses.replace(con_pasos, pasos=[]) == sin_pasos


def _problema_aleatorio(semilla: int) -> ProblemaGrafo:
    """Grafo no dirigido conexo de 10 nodos: un árbol aleatorio más aristas extra."""
    azar = random.Random(semilla)
    nodos = [f"N{i}" for i in range(10)]
    adyacencia: dict[str, dict[str, float]] = {nodo: {} for nodo in nodos}

    def unir(a: str, b: str) -> None:
        adyacencia[a][b] = 1.0
        adyacencia[b][a] = 1.0

    orden = nodos[:]
    azar.shuffle(orden)
    for i in range(1, len(orden)):
        unir(orden[i], orden[azar.randrange(i)])  # árbol de expansión: conexo
    for _ in range(azar.randint(0, 6)):
        a, b = azar.sample(nodos, 2)
        unir(a, b)
    return ProblemaGrafo(adyacencia=adyacencia, dirigido=False, ponderado=False, tipo="grafo")


def test_propiedad_minimo_de_pasos():
    for semilla in range(100):
        problema = _problema_aleatorio(semilla)
        grafo = nx.Graph(
            (origen, destino)
            for origen, vecinos in problema.adyacencia.items()
            for destino in vecinos
        )
        extremos = random.Random(f"extremos-{semilla}")
        inicio, objetivo = extremos.sample(list(problema.adyacencia), 2)
        res = bfs(crear_espacio(problema), inicio, objetivo)
        donde = f"semilla {semilla}"
        assert res.encontrada is True, donde
        assert res.ruta[0] == inicio and res.ruta[-1] == objetivo, donde
        assert all(grafo.has_edge(a, b) for a, b in zip(res.ruta, res.ruta[1:])), donde
        assert len(res.ruta) - 1 == nx.shortest_path_length(grafo, inicio, objetivo), donde


@pytest.mark.parametrize("inicio, objetivo", [("A", "H"), ("B", "G"), ("D", "F")])
def test_tabla_igual_a_clase(inicio, objetivo):
    grafo = json.loads((EJEMPLOS / "grafo_lista.json").read_text(encoding="utf-8"))
    esp = _espacio("grafo_lista.json")
    tabla, _ = pasos_a_dataframe(bfs(esp, inicio, objetivo), esp)
    filas_clase = bfs_clase(inicio, objetivo, grafo)

    assert len(tabla) == len(filas_clase)
    for i, esperada in enumerate(filas_clase):
        obtenida = tabla.iloc[i]
        # La fila del objetivo se compara solo hasta extraer: el notebook sale antes de expandir.
        columnas = ["Frontera antes", "Nodo extraído"]
        if esperada["Nodo extraído"] != objetivo:
            columnas += ["Vecinos", "Agregados", "Frontera después"]
        for columna in columnas:
            assert obtenida[columna] == esperada[columna], f"fila {i}, columna {columna}"
    assert filas_clase[-1]["Nodo extraído"] == objetivo
    assert tabla.iloc[-1]["Nodo extraído"] == objetivo


# --- casos límite (los reutilizan las pruebas compartidas de todos los algoritmos) ---


def test_inicio_igual_objetivo():
    res = bfs(_espacio("grafo_costos.json"), "C", "C")
    assert res.encontrada is True
    assert res.ruta == ["C"]
    assert res.costo == 0.0
    assert res.orden_expansion == ["C"]
    assert res.expansiones == 1
    assert res.generados == 1
    assert len(res.pasos) == 1
    assert res.pasos[0].vecinos == [] and res.pasos[0].agregados == []


def test_inalcanzable():
    esp = _espacio_grafo({"A": ["B"], "B": ["A"], "C": []})
    res = bfs(esp, "A", "C")
    assert res.encontrada is False
    assert res.ruta is None
    assert res.costo is None
    assert res.orden_expansion == ["A", "B"]
    assert res.expansiones == 2
    assert res.generados == 2
    assert res.notas == [NOTA_SIN_RUTA]
    # Sin fila de objetivo: la última iteración sí expandió su nodo y la fila quedó vacía.
    assert res.pasos[-1].actual == "B"
    assert res.pasos[-1].frontera_despues == []


def test_inalcanzable_en_laberinto():
    esp = crear_espacio(ProblemaLaberinto(matriz=[[0, 1], [1, 0]]))
    res = bfs(esp, (0, 0), (1, 1))
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.orden_expansion == [(0, 0)]
    assert NOTA_SIN_RUTA in res.notas


def test_laberinto_de_una_celda():
    esp = crear_espacio(ProblemaLaberinto(matriz=[[0]]))
    res = bfs(esp, (0, 0), (0, 0))
    assert res.encontrada is True
    assert res.ruta == [(0, 0)]
    assert res.costo == 0.0


@pytest.mark.parametrize(
    "ejemplo, inicio, objetivo, problemas",
    [
        ("grafo_lista.json", "Z", "H", ["inicio", "Z"]),
        ("grafo_lista.json", "A", "Z", ["objetivo", "Z"]),
        ("laberinto_notas.json", (0, 2), (3, 3), ["inicio", "(0, 2)"]),  # pared
        ("laberinto_notas.json", (0, 0), (9, 9), ["objetivo", "(9, 9)"]),  # fuera de la matriz
    ],
)
def test_estado_invalido_no_lanza(ejemplo, inicio, objetivo, problemas):
    res = bfs(_espacio(ejemplo), inicio, objetivo)
    assert res.encontrada is False
    assert res.ruta is None
    assert res.costo is None
    assert res.orden_expansion == []
    assert res.pasos == []
    assert res.expansiones == 0
    assert res.generados == 0
    assert len(res.notas) == 1
    assert all(texto in res.notas[0] for texto in problemas)


def test_inicio_y_objetivo_invalidos_dan_dos_notas():
    res = bfs(_espacio("grafo_lista.json"), "Y", "Z")
    assert res.encontrada is False
    assert len(res.notas) == 2
    assert "inicio" in res.notas[0] and "Y" in res.notas[0]
    assert "objetivo" in res.notas[1] and "Z" in res.notas[1]


def test_estado_de_otro_tipo_no_lanza():
    res = bfs(_espacio("grafo_lista.json"), 5, None)
    assert res.encontrada is False
    assert len(res.notas) == 2


def test_nota_de_costos_tambien_con_entrada_invalida():
    res = bfs(_espacio("grafo_costos.json"), "Z", "H")
    assert res.notas[0] == NOTA_COSTOS
    assert len(res.notas) == 2


# --- registro de algoritmos ---


def test_registro_de_bfs():
    assert "BFS" in ALGORITMOS
    assert ALGORITMOS["BFS"] == Algoritmo("BFS", bfs, False)
    assert ALGORITMOS["BFS"].requiere_heuristica is False
    with pytest.raises(dataclasses.FrozenInstanceError):
        ALGORITMOS["BFS"].nombre = "otro"


def test_el_registro_ejecuta_el_algoritmo():
    algoritmo = ALGORITMOS["BFS"]
    res = algoritmo.funcion(_espacio("grafo_lista.json"), "A", "H", registrar=False)
    assert res.algoritmo == algoritmo.nombre
    assert res.ruta == ["A", "B", "E", "H"]


def test_con_tope_la_nota_de_costos_sigue_primero_y_la_del_tope_va_despues(monkeypatch):
    esp = _espacio("grafo_costos.json")
    completo = bfs(esp, "A", "H")
    monkeypatch.setattr("integradora.busqueda.resultado.MAX_PASOS_REGISTRADOS", 2)
    res = bfs(esp, "A", "H")
    assert res.notas == [
        NOTA_COSTOS,
        f"Solo se registraron los primeros 2 pasos de {completo.expansiones}; "
        "el algoritmo corrió completo.",
    ]
    assert res.notas[1].startswith(PREFIJO_TOPE_DE_PASOS)
    assert [paso.actual for paso in res.pasos] == completo.orden_expansion[:2]
    assert res.ruta == completo.ruta == ["A", "B", "E", "H"]
    assert res.costo == completo.costo == 14.0


def test_con_tope_los_pasos_guardados_son_identicos_a_los_del_registro_completo(monkeypatch):
    esp = _espacio("laberinto_notas.json")
    completo = bfs(esp, (0, 0), (3, 3))
    assert len(completo.pasos) > 5
    monkeypatch.setattr("integradora.busqueda.resultado.MAX_PASOS_REGISTRADOS", 5)
    res = bfs(esp, (0, 0), (3, 3))
    assert res.pasos == completo.pasos[:5]
    # Cada paso conserva lo que tenía: la frontera y los visitados de ese momento.
    assert res.pasos[-1].visitados == completo.pasos[4].visitados
    assert res.pasos[-1].frontera_despues == completo.pasos[4].frontera_despues


def test_padre_del_nodo_extraido():
    esp = _espacio("grafo_lista.json")
    res = bfs(esp, "A", "H")
    tabla, _ = pasos_a_dataframe(res, esp)
    padres = dict(zip(tabla["Nodo extraído"], tabla["Padre"]))
    assert padres == {"A": "—", "B": "A", "C": "A", "D": "B", "E": "B", "F": "C", "G": "D", "H": "E"}
    assert res.pasos[0].extra["padre"] is None  # el inicio no tiene padre
    assert res.pasos[3].actual == "D" and res.pasos[3].extra["padre"] == "B"
