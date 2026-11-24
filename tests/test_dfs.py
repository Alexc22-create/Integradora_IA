"""Pruebas de DFS (búsqueda en profundidad) y de su registro.

Los casos límite que comparten todos los algoritmos (inicio igual a objetivo,
inalcanzable, nombres raros, extremos inválidos, propiedades en grafos
aleatorios) están en ``test_casos_limite_busqueda.py``.
"""
import json
from pathlib import Path

import pytest

from integradora.busqueda import ALGORITMOS, Algoritmo
from integradora.busqueda.dfs import dfs
from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import (
    NOTA_SIN_RUTA,
    PREFIJO_TOPE_DE_PASOS,
    pasos_a_dataframe,
)
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import ProblemaGrafo
from tests.referencia_clase import dfs_clase
from tests.utiles import espacio_de_ejemplo, espacio_grafo

EJEMPLOS = Path(__file__).resolve().parent.parent / "ejemplos_json"

COLUMNAS_DFS = [
    "Paso",
    "Frontera antes",
    "Nodo extraído",
    "Padre",
    "Vecinos",
    "Agregados",
    "Frontera después",
    "Visitados",
]
NOTA_COSTOS = "DFS no minimiza costo"


def test_golden_grafo_clase():
    res = dfs(espacio_de_ejemplo("grafo_lista.json"), "A", "H")
    assert res.algoritmo == "DFS"
    assert res.encontrada is True
    assert res.ruta == ["A", "B", "E", "H"]
    assert res.orden_expansion == ["A", "B", "D", "G", "E", "H"]
    assert res.expansiones == 6
    assert res.generados == 7
    assert res.costo == 3.0
    assert res.tiempo_s is None
    # La pila se muestra de la base a la cima: C queda debajo de B, y B sale primero.
    assert res.pasos[0].agregados == ["C", "B"]
    assert res.pasos[0].frontera_despues == ["C", "B"]


def test_tabla():
    esp = espacio_de_ejemplo("grafo_lista.json")
    tabla, truncada = pasos_a_dataframe(dfs(esp, "A", "H"), esp)
    assert truncada is False
    assert list(tabla.columns) == COLUMNAS_DFS
    primera = tabla.iloc[0]
    assert primera["Frontera antes"] == "[A]"
    assert primera["Nodo extraído"] == "A"
    assert primera["Vecinos"] == "[B, C]"
    assert primera["Agregados"] == "[C, B]"
    assert primera["Frontera después"] == "[C, B]"
    assert len(tabla) == 6


def test_pasos_del_grafo_de_clase():
    res = dfs(espacio_de_ejemplo("grafo_lista.json"), "A", "H")
    # Iteraciones numeradas desde 0, como en el notebook de clase.
    assert [paso.iteracion for paso in res.pasos] == list(range(6))
    primero, segundo, tercero, cuarto = res.pasos[:4]
    assert primero.frontera_antes == ["A"]
    assert primero.actual == "A"
    assert primero.vecinos == ["B", "C"]  # en el orden del grafo, no el de la pila
    assert primero.agregados == ["C", "B"]
    assert primero.frontera_despues == ["C", "B"]
    assert primero.visitados == ["A", "C", "B"]
    # Sale B, la cima. A ya estaba visitado: es vecino de B pero no se agrega.
    assert segundo.frontera_antes == ["C", "B"]
    assert segundo.actual == "B"
    assert segundo.vecinos == ["A", "D", "E"]
    assert segundo.agregados == ["E", "D"]
    assert segundo.frontera_despues == ["C", "E", "D"]
    assert segundo.visitados == ["A", "C", "B", "E", "D"]
    # Sale D; su vecino B ya estaba visitado, así que solo se agrega G.
    assert tercero.actual == "D"
    assert tercero.agregados == ["G"]
    assert tercero.frontera_despues == ["C", "E", "G"]
    # G no agrega nada: sus dos vecinos ya estaban visitados.
    assert cuarto.actual == "G"
    assert cuarto.vecinos == ["D", "E"]
    assert cuarto.agregados == []
    assert cuarto.frontera_despues == ["C", "E"]


def test_visitados_en_orden_de_entrada():
    # El notebook imprime los visitados ordenados; la tabla los da en el orden en que
    # entraron a la pila (aquí B, E, D, A no es el orden alfabético).
    res = dfs(espacio_de_ejemplo("grafo_lista.json"), "B", "G")
    assert res.pasos[0].visitados == ["B", "E", "D", "A"]


def test_fila_del_objetivo_no_expande():
    res = dfs(espacio_de_ejemplo("grafo_lista.json"), "A", "H")
    ultimo = res.pasos[-1]
    assert ultimo.actual == "H"
    assert ultimo.frontera_antes == ["C", "H"]
    assert ultimo.vecinos == []
    assert ultimo.agregados == []
    assert ultimo.frontera_despues == ["C"]  # la pila tras extraer H; no se expande
    assert ultimo.visitados == ["A", "C", "B", "E", "D", "G", "H"]


def test_se_marca_al_entrar_a_la_pila():
    # C entra a la pila desde A, antes de que B lo vea; al estar ya visitado, B no lo
    # vuelve a agregar y la ruta es A -> C. Un DFS recursivo daría A -> B -> C.
    esp = espacio_grafo({"A": ["B", "C"], "B": ["C"], "C": []})
    res = dfs(esp, "A", "C")
    assert res.ruta == ["A", "C"]
    assert res.orden_expansion == ["A", "B", "C"]
    assert res.generados == 3
    assert res.pasos[1].actual == "B"
    assert res.pasos[1].vecinos == ["C"]
    assert res.pasos[1].agregados == []


def test_golden_laberinto_notas():
    esp = espacio_de_ejemplo("laberinto_notas.json")
    res = dfs(esp, (0, 0), (3, 3))
    assert res.encontrada is True
    assert res.ruta == [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (2, 3), (3, 3)]
    assert res.orden_expansion == [
        (0, 0),
        (0, 1),
        (1, 1),
        (2, 1),
        (2, 0),
        (3, 0),
        (2, 2),
        (2, 3),
        (1, 3),
        (0, 3),
        (3, 3),
    ]
    assert res.expansiones == 11
    assert res.generados == 11
    assert res.costo == 6.0
    # Los vecinos salen en el orden del laberinto (arriba, abajo, izquierda, derecha) y la
    # pila los guarda al revés: la izquierda (2, 0) queda en la cima y se explora primero.
    assert res.pasos[3].actual == (2, 1)
    assert res.pasos[3].vecinos == [(1, 1), (2, 0), (2, 2)]
    assert res.pasos[3].agregados == [(2, 2), (2, 0)]
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla.iloc[3]["Nodo extraído"] == "(2, 1)"
    assert tabla.iloc[3]["Agregados"] == "[(2, 2), (2, 0)]"
    assert tabla.iloc[3]["Frontera después"] == "[(2, 2), (2, 0)]"


def test_laberinto_clase_ruta_valida():
    problema = cargar_ejemplo("laberinto_clase.json").problema
    res = dfs(crear_espacio(problema), problema.inicio, problema.objetivo)
    assert res.encontrada is True
    assert res.ruta[0] == (0, 0)
    assert res.ruta[-1] == (9, 11)
    for (fila_a, col_a), (fila_b, col_b) in zip(res.ruta, res.ruta[1:]):
        assert abs(fila_a - fila_b) + abs(col_a - col_b) == 1
        assert problema.matriz[fila_b][col_b] == 0
    assert problema.matriz[0][0] == 0
    # DFS no minimiza pasos: la ruta no puede ser más corta que la de BFS (26 pasos).
    assert len(res.ruta) - 1 >= 26
    assert res.costo == float(len(res.ruta) - 1)


def test_ignora_costos_y_lo_dice():
    res = dfs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    assert res.ruta == ["A", "B", "E", "H"]
    assert res.costo == 14.0  # la ruta de menor costo, A-C-F-H, cuesta 9
    assert res.notas == [NOTA_COSTOS]


def test_sin_nota_de_costos_si_no_es_ponderado():
    res = dfs(espacio_de_ejemplo("grafo_lista.json"), "A", "H")
    assert res.notas == []
    res = dfs(espacio_de_ejemplo("laberinto_notas.json"), (0, 0), (3, 3))
    assert res.notas == []


def test_nota_de_costos_tambien_con_entrada_invalida():
    res = dfs(espacio_de_ejemplo("grafo_costos.json"), "Z", "H")
    assert res.encontrada is False
    assert res.notas[0] == NOTA_COSTOS
    assert len(res.notas) == 2


def test_nota_de_costos_va_antes_de_la_de_ruta_inexistente():
    problema = ProblemaGrafo(
        adyacencia={"A": {"B": 2.0}, "B": {}, "C": {}},
        dirigido=True,
        ponderado=True,
        tipo="grafo",
    )
    res = dfs(crear_espacio(problema), "A", "C")
    assert res.encontrada is False
    assert res.notas == [NOTA_COSTOS, NOTA_SIN_RUTA]


def test_inicio_igual_objetivo_no_expande_nada_mas():
    res = dfs(espacio_de_ejemplo("grafo_costos.json"), "C", "C")
    assert res.ruta == ["C"]
    assert res.costo == 0.0
    assert res.orden_expansion == ["C"]
    assert res.expansiones == 1
    assert res.generados == 1
    assert len(res.pasos) == 1
    assert res.pasos[0].frontera_antes == ["C"]
    assert res.pasos[0].vecinos == [] and res.pasos[0].agregados == []
    assert res.pasos[0].frontera_despues == []


def test_inalcanzable_notas_y_contadores():
    esp = espacio_grafo({"A": ["B"], "B": ["A"], "C": []})
    res = dfs(esp, "A", "C")
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.orden_expansion == ["A", "B"]
    assert res.expansiones == 2
    assert res.generados == 2
    assert res.notas == [NOTA_SIN_RUTA]
    # Sin fila de objetivo: la última iteración sí expandió su nodo y la pila quedó vacía.
    assert res.pasos[-1].actual == "B"
    assert res.pasos[-1].frontera_despues == []


@pytest.mark.parametrize("inicio, objetivo", [("A", "H"), ("B", "G"), ("D", "F")])
def test_tabla_igual_a_clase(inicio, objetivo):
    grafo = json.loads((EJEMPLOS / "grafo_lista.json").read_text(encoding="utf-8"))
    esp = espacio_de_ejemplo("grafo_lista.json")
    tabla, _ = pasos_a_dataframe(dfs(esp, inicio, objetivo), esp)
    filas_clase = dfs_clase(inicio, objetivo, grafo)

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


# --- registro de algoritmos ---


def test_registro_de_dfs():
    assert "DFS" in ALGORITMOS
    assert ALGORITMOS["DFS"] == Algoritmo("DFS", dfs, False)
    assert ALGORITMOS["DFS"].requiere_heuristica is False


def test_el_registro_ejecuta_el_algoritmo():
    algoritmo = ALGORITMOS["DFS"]
    res = algoritmo.funcion(espacio_de_ejemplo("grafo_lista.json"), "A", "H", registrar=False)
    assert res.algoritmo == algoritmo.nombre
    assert res.ruta == ["A", "B", "E", "H"]


def test_con_tope_la_nota_de_costos_sigue_primero_y_la_del_tope_va_despues(monkeypatch):
    esp = espacio_de_ejemplo("grafo_costos.json")
    completo = dfs(esp, "A", "H")
    assert completo.expansiones > 2
    monkeypatch.setattr("integradora.busqueda.resultado.MAX_PASOS_REGISTRADOS", 2)
    res = dfs(esp, "A", "H")
    assert res.notas == [
        NOTA_COSTOS,
        f"Solo se registraron los primeros 2 pasos de {completo.expansiones}; "
        "el algoritmo corrió completo.",
    ]
    assert res.notas[1].startswith(PREFIJO_TOPE_DE_PASOS)
    assert [paso.actual for paso in res.pasos] == completo.orden_expansion[:2]
    assert res.ruta == completo.ruta and res.costo == completo.costo


def test_con_tope_sin_ruta_las_notas_van_en_orden(monkeypatch):
    esp = espacio_grafo({"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": [], "Z": []})
    completo = dfs(esp, "A", "Z")
    assert completo.notas == [NOTA_SIN_RUTA] and completo.expansiones == 4
    monkeypatch.setattr("integradora.busqueda.resultado.MAX_PASOS_REGISTRADOS", 2)
    res = dfs(esp, "A", "Z")
    assert res.notas == [
        "Solo se registraron los primeros 2 pasos de 4; el algoritmo corrió completo.",
        NOTA_SIN_RUTA,
    ]
    assert len(res.pasos) == 2 and res.encontrada is False


def test_padre_del_nodo_extraido():
    esp = espacio_de_ejemplo("grafo_lista.json")
    res = dfs(esp, "A", "H")
    tabla, _ = pasos_a_dataframe(res, esp)
    # La pila saca B antes que C, y de B primero D: el padre es quien metió el nodo en la pila.
    assert tabla["Nodo extraído"].tolist() == ["A", "B", "D", "G", "E", "H"]
    assert tabla["Padre"].tolist() == ["—", "A", "B", "D", "B", "E"]
