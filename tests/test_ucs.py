"""Pruebas de UCS (búsqueda de costo uniforme) y de su registro.

Los casos límite que comparten todos los algoritmos (inicio igual a objetivo,
inalcanzable, nombres raros, extremos inválidos, propiedades en grafos
aleatorios) están en ``test_casos_limite_busqueda.py``.
"""
import dataclasses
import json
import random
import time
from pathlib import Path

import networkx as nx
import pytest

from integradora.busqueda import ALGORITMOS, Algoritmo
from integradora.busqueda.resultado import (
    NOTA_SIN_RUTA,
    PREFIJO_ENTRADA_IGNORADA,
    PREFIJO_TOPE_DE_PASOS,
    Paso,
    pasos_a_dataframe,
)
from integradora.busqueda.ucs import ucs
from integradora.datos.cargador import cargar_ejemplo
from tests.referencia_clase import ucs_clase
from tests.utiles import (
    con_limite,
    con_tope,
    espacio_de_ejemplo,
    espacio_grafo,
    espacio_grafo_con_costos,
    espacio_laberinto,
)

EJEMPLOS = Path(__file__).resolve().parent.parent / "ejemplos_json"

COLUMNAS_UCS = [
    "Paso",
    "Frontera (g, nodo)",
    "Nodo extraído",
    "Padre",
    "g",
    "Vecinos con nuevo costo",
    "Actualización de costos y padres",
    "Mejores costos",
]
NOTA_NEGATIVO = "UCS requiere costos no negativos: la arista {origen} → {destino} cuesta {costo}"

# Los dos ciclos de costo negativo con los que se prueba que ``ucs`` nunca se cuelga.
CICLO_NEGATIVO = {"A": {"B": -1, "C": 4}, "B": {"A": -1}, "C": {}}


# --- grafo de clase (grafo_costos.json, A → H) ---


def test_golden():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    assert res.algoritmo == "UCS"
    assert res.encontrada is True
    assert res.ruta == ["A", "C", "F", "H"]
    assert res.costo == 9.0
    assert res.orden_expansion == ["A", "B", "C", "D", "E", "F", "G", "H"]
    assert res.expansiones == 8
    assert res.generados == 11  # cada push, el inicio incluido
    assert res.tiempo_s is None


def test_entradas_ignoradas():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    ignoradas = [nota for nota in res.notas if nota.startswith("Entrada ignorada")]
    assert len(ignoradas) == 2
    # E y G ya se habían mejorado (a 6 y a 8); sus entradas con costo 9 quedaron obsoletas.
    assert res.notas == ["Entrada ignorada: E con costo 9", "Entrada ignorada: G con costo 9"]


def test_las_entradas_ignoradas_no_son_filas_ni_consumen_iteracion():
    esp = espacio_de_ejemplo("grafo_costos.json")
    res = ucs(esp, "A", "H")
    assert [paso.iteracion for paso in res.pasos] == list(range(8))
    assert [paso.actual for paso in res.pasos] == res.orden_expansion
    tabla, _ = pasos_a_dataframe(res, esp)
    assert len(tabla) == 8
    assert tabla["Paso"].tolist() == list(range(8))


def test_tabla_mejoras():
    esp = espacio_de_ejemplo("grafo_costos.json")
    tabla, _ = pasos_a_dataframe(ucs(esp, "A", "H"), esp)
    fila = tabla[tabla["Nodo extraído"] == "C"].iloc[0]
    # E ya costaba 9 (por B) y ahora 6 (por C): mejora; F se descubre con 7.
    assert fila["Actualización de costos y padres"] == "E: 9 → 6 (padre B → C), F: 7 (padre C)"


def test_mejores_costos_finales():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    assert res.pasos[-1].extra["mejor_costo"]["H"] == 9.0
    assert res.pasos[-1].extra["g"] == 9.0


def test_costos_cero():
    esp = espacio_grafo_con_costos({"A": {"B": 0}, "B": {"C": 0}, "C": {}})
    with con_limite(5):
        res = ucs(esp, "A", "C")
    assert res.encontrada is True
    assert res.ruta == ["A", "B", "C"]
    assert res.costo == 0.0

    # Un ciclo de costo cero tampoco da vueltas: 0 + 0 no mejora el costo conocido.
    esp = espacio_grafo_con_costos({"A": {"B": 0}, "B": {"A": 0, "C": 0}, "C": {}})
    with con_limite(5):
        res = ucs(esp, "A", "C")
    assert res.ruta == ["A", "B", "C"] and res.costo == 0.0
    assert res.generados == 3


def test_laberinto_clase():
    problema = cargar_ejemplo("laberinto_clase.json").problema
    res = ucs(espacio_de_ejemplo("laberinto_clase.json"), problema.inicio, problema.objetivo)
    assert res.encontrada is True
    assert res.costo == 26.0
    assert res.ruta[0] == (0, 0) and res.ruta[-1] == (9, 11)
    assert len(res.ruta) - 1 == 26
    # Con costo uniforme nunca aparece un camino más barato: no hay entradas obsoletas.
    assert res.notas == []


def _grafo_dirigido_con_costos(semilla: int) -> dict[str, dict[str, int]]:
    """Grafo dirigido de 10 nodos con costos enteros de 0 a 9 y densidad según la semilla."""
    azar = random.Random(semilla)
    nodos = [f"N{i}" for i in range(10)]
    probabilidad = azar.uniform(0.05, 0.4)
    return {
        origen: {
            destino: azar.randint(0, 9)
            for destino in nodos
            if destino != origen and azar.random() < probabilidad
        }
        for origen in nodos
    }


def test_propiedad_dijkstra():
    for semilla in range(100):
        adyacencia = _grafo_dirigido_con_costos(semilla)
        grafo = nx.DiGraph()
        grafo.add_nodes_from(adyacencia)
        for origen, destinos in adyacencia.items():
            for destino, costo in destinos.items():
                grafo.add_edge(origen, destino, weight=costo)
        extremos = random.Random(f"extremos-{semilla}")
        inicio, objetivo = extremos.choice(list(adyacencia)), extremos.choice(list(adyacencia))
        res = ucs(espacio_grafo_con_costos(adyacencia), inicio, objetivo)
        donde = f"semilla {semilla}, de {inicio} a {objetivo}"
        assert res.encontrada == nx.has_path(grafo, inicio, objetivo), donde
        if res.encontrada:
            esperado = nx.dijkstra_path_length(grafo, inicio, objetivo, weight="weight")
            assert res.costo == esperado, donde
            # La ruta devuelta es real y su costo es la suma de sus aristas.
            assert res.ruta[0] == inicio and res.ruta[-1] == objetivo, donde
            aristas = list(zip(res.ruta, res.ruta[1:]))
            assert all(grafo.has_edge(*arista) for arista in aristas), donde
            assert res.costo == sum(grafo.edges[arista]["weight"] for arista in aristas), donde
            # El g del último paso y el mejor costo del objetivo son el costo de la ruta.
            assert res.pasos[-1].extra["g"] == res.costo, donde
            assert res.pasos[-1].extra["mejor_costo"][objetivo] == res.costo, donde
        else:
            assert res.ruta is None and res.costo is None, donde
            assert NOTA_SIN_RUTA in res.notas, donde


# --- tabla ---


def test_tabla():
    esp = espacio_de_ejemplo("grafo_costos.json")
    tabla, truncada = pasos_a_dataframe(ucs(esp, "A", "H"), esp)
    assert truncada is False
    assert list(tabla.columns) == COLUMNAS_UCS
    assert len(tabla) == 8
    # Ninguna columna sale vacía: una errata en el nombre de una clave de ``extra``
    # la dejaría así.
    for columna in COLUMNAS_UCS:
        assert tabla[columna].notna().any(), columna

    assert tabla["g"].tolist() == [0, 2, 5, 6, 6, 7, 8, 9]
    assert tabla["Nodo extraído"].tolist() == ["A", "B", "C", "D", "E", "F", "G", "H"]
    primera = tabla.iloc[0]
    assert primera["Frontera (g, nodo)"] == "[(0, A)]"
    assert primera["Vecinos con nuevo costo"] == "B: 2, C: 5"
    assert primera["Actualización de costos y padres"] == "B: 2 (padre A), C: 5 (padre A)"
    assert primera["Mejores costos"] == "A: 0, B: 2, C: 5"
    # Los costos y el nodo se muestran como en clase; las entradas obsoletas siguen en la
    # frontera hasta que se extraen (el (9, E) viejo).
    tercera = tabla.iloc[2]
    assert tercera["Frontera (g, nodo)"] == "[(5, C), (6, D), (9, E)]"
    assert tercera["Vecinos con nuevo costo"] == "A: 10, E: 6, F: 7"
    assert tercera["Mejores costos"] == "A: 0, B: 2, C: 5, D: 6, E: 6, F: 7"
    cuarta = tabla.iloc[3]
    assert cuarta["Frontera (g, nodo)"] == "[(6, D), (6, E), (7, F), (9, E)]"


def test_fila_de_una_expansion_sin_mejoras_y_fila_del_objetivo():
    esp = espacio_de_ejemplo("grafo_costos.json")
    tabla, _ = pasos_a_dataframe(ucs(esp, "A", "H"), esp)
    # G (g = 8) ve a D y a E, pero ninguno mejora: la celda de mejoras queda vacía.
    g = tabla[tabla["Nodo extraído"] == "G"].iloc[0]
    assert g["Vecinos con nuevo costo"] == "D: 11, E: 10"
    assert g["Actualización de costos y padres"] == ""
    # La fila del objetivo no expande: sin vecinos ni mejoras, pero con la frontera de antes.
    ultima = tabla.iloc[-1]
    assert ultima["Nodo extraído"] == "H"
    assert ultima["Frontera (g, nodo)"] == "[(9, H), (11, H)]"
    assert ultima["Vecinos con nuevo costo"] == ""
    assert ultima["Actualización de costos y padres"] == ""
    assert ultima["Mejores costos"] == "A: 0, B: 2, C: 5, D: 6, E: 6, F: 7, G: 8, H: 9"


def test_las_columnas_numericas_siguen_siendo_numericas():
    esp = espacio_de_ejemplo("grafo_costos.json")
    tabla, _ = pasos_a_dataframe(ucs(esp, "A", "H"), esp)
    assert tabla["g"].dtype == float
    assert tabla["Paso"].dtype == int


def test_pasos_en_crudo():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    primero, segundo, tercero = res.pasos[:3]
    assert primero.actual == "A"
    assert primero.frontera_antes == [(0.0, "A")]
    assert primero.vecinos == ["B", "C"]  # estados sueltos, en el orden del grafo
    assert primero.agregados == ["B", "C"]
    assert primero.frontera_despues == [(2.0, "B"), (5.0, "C")]
    assert primero.visitados == ["A"]
    assert set(primero.extra) == {
        "g", "padre", "mejor_costo", "Vecinos con nuevo costo", "Actualización de costos y padres"
    }
    assert primero.extra["g"] == 0.0
    assert primero.extra["mejor_costo"] == {"A": 0.0, "B": 2.0, "C": 5.0}
    assert primero.extra["Vecinos con nuevo costo"] == {"B": 2.0, "C": 5.0}
    assert primero.extra["Actualización de costos y padres"] == "B: 2 (padre A), C: 5 (padre A)"
    # En B, A no mejora (4 > 0): solo D y E se agregan.
    assert segundo.vecinos == ["A", "D", "E"]
    assert segundo.agregados == ["D", "E"]
    assert segundo.frontera_despues == [(5.0, "C"), (6.0, "D"), (9.0, "E")]
    assert segundo.visitados == ["A", "B"]
    # En C, E mejora de 9 a 6: la entrada vieja sigue en la frontera hasta que se ignore.
    assert tercero.agregados == ["E", "F"]
    assert tercero.frontera_despues == [(6.0, "D"), (6.0, "E"), (7.0, "F"), (9.0, "E")]


def test_el_mejor_costo_de_cada_paso_es_una_copia_de_ese_momento():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    assert res.pasos[0].extra["mejor_costo"] == {"A": 0.0, "B": 2.0, "C": 5.0}
    assert res.pasos[2].extra["mejor_costo"]["E"] == 6.0
    assert res.pasos[1].extra["mejor_costo"]["E"] == 9.0
    assert len({id(paso.extra["mejor_costo"]) for paso in res.pasos}) == len(res.pasos)
    assert [len(paso.extra["mejor_costo"]) for paso in res.pasos] == [3, 5, 6, 7, 8, 8, 8, 8]


def test_g_y_los_mejores_costos_son_siempre_floats():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    for paso in res.pasos:
        assert isinstance(paso.extra["g"], float)
        assert all(isinstance(costo, float) for costo in paso.extra["mejor_costo"].values())
        assert all(isinstance(g, float) for g, _nodo in paso.frontera_antes + paso.frontera_despues)
    assert isinstance(res.costo, float)


def test_las_listas_de_un_paso_no_se_comparten_con_la_frontera_viva():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    for anterior, siguiente in zip(res.pasos, res.pasos[1:]):
        assert anterior.frontera_despues is not siguiente.frontera_antes
    assert res.pasos[0].frontera_antes == [(0.0, "A")]  # no creció después


def test_tabla_en_laberinto():
    esp = espacio_de_ejemplo("laberinto_notas.json")
    res = ucs(esp, (0, 0), (3, 3))
    tabla, _ = pasos_a_dataframe(res, esp)
    for columna in COLUMNAS_UCS:
        assert tabla[columna].notna().any(), columna
    primera = tabla.iloc[0]
    assert primera["Frontera (g, nodo)"] == "[(0, (0, 0))]"
    assert primera["Nodo extraído"] == "(0, 0)"
    assert primera["Vecinos con nuevo costo"] == "(0, 1): 1"
    assert primera["Actualización de costos y padres"] == "(0, 1): 1 (padre (0, 0))"
    assert primera["Mejores costos"] == "(0, 0): 0, (0, 1): 1"
    assert tabla.iloc[1]["Frontera (g, nodo)"] == "[(1, (0, 1))]"


# --- desempate ---


def test_desempate_por_nombre_del_nodo():
    # C está antes que B en el grafo, pero a igual costo sale primero B: (costo, nodo).
    esp = espacio_grafo_con_costos({"A": {"C": 1, "B": 1}, "B": {"D": 1}, "C": {"D": 1}, "D": {}})
    res = ucs(esp, "A", "D")
    assert res.orden_expansion == ["A", "B", "C", "D"]
    assert res.ruta == ["A", "B", "D"]  # D llega por B primero; por C ya no mejora (2 no es < 2)
    assert res.generados == 4


def test_desempate_en_laberinto_por_fila_y_columna():
    # Los movimientos son arriba, abajo, izquierda, derecha, pero a igual costo la cola
    # ordena las celdas por (fila, columna).
    res = ucs(espacio_laberinto([[0, 0, 0]] * 3), (1, 1), (0, 0))
    assert res.orden_expansion[:5] == [(1, 1), (0, 1), (1, 0), (1, 2), (2, 1)]
    assert res.costo == 2.0


# --- bordes ---


def test_inicio_igual_objetivo_no_expande_nada_mas():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "C", "C")
    assert res.ruta == ["C"]
    assert res.costo == 0.0
    assert res.orden_expansion == ["C"]
    assert res.expansiones == 1
    assert res.generados == 1
    assert len(res.pasos) == 1
    assert res.pasos[0].frontera_antes == [(0.0, "C")]
    assert res.pasos[0].vecinos == [] and res.pasos[0].agregados == []
    assert res.pasos[0].frontera_despues == []
    assert res.notas == []


def test_inalcanzable_con_entradas_ignoradas_las_notas_van_en_orden():
    esp = espacio_grafo_con_costos({"A": {"B": 5, "C": 1}, "C": {"B": 1}, "B": {}, "Z": {}})
    res = ucs(esp, "A", "Z")
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.orden_expansion == ["A", "C", "B"]
    assert res.expansiones == 3
    assert res.generados == 4
    assert res.notas == ["Entrada ignorada: B con costo 5", NOTA_SIN_RUTA]
    assert res.pasos[-1].actual == "B"
    assert res.pasos[-1].frontera_despues == [(5.0, "B")]  # la obsoleta sigue hasta ignorarse


def test_sin_registrar_solo_omite_los_pasos_pero_conserva_las_notas():
    esp = espacio_de_ejemplo("grafo_costos.json")
    con_pasos = ucs(esp, "A", "H")
    sin_pasos = ucs(esp, "A", "H", registrar=False)
    assert con_pasos.pasos != [] and sin_pasos.pasos == []
    assert sin_pasos.notas == ["Entrada ignorada: E con costo 9", "Entrada ignorada: G con costo 9"]
    assert dataclasses.replace(con_pasos, pasos=[]) == sin_pasos


def test_entrada_invalida_solo_lleva_las_notas_del_problema():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "Z", "H")
    assert res.encontrada is False
    assert res.pasos == [] and res.generados == 0 and res.expansiones == 0
    assert res.notas == [
        "El inicio Z no es un estado del problema (no existe o está bloqueado)."
    ]


def test_no_hay_nota_de_costos_aunque_el_grafo_sea_ponderado():
    # A diferencia de BFS y DFS, UCS sí usa los costos: no necesita avisar nada. Lo único
    # que puede anotar en un grafo válido son las entradas obsoletas que ignora.
    res = ucs(espacio_de_ejemplo("grafo_costos_notas.json"), "A", "H")
    assert res.encontrada is True
    assert all(nota.startswith("Entrada ignorada: ") for nota in res.notas)
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "C", "C")
    assert res.notas == []


def test_coincide_con_dijkstra_en_todos_los_pares_de_los_ejemplos():
    for ejemplo in ("grafo_costos.json", "grafo_costos_notas.json", "grafo_extendido.json"):
        problema = cargar_ejemplo(ejemplo).problema
        grafo = nx.DiGraph()
        for origen, destinos in problema.adyacencia.items():
            grafo.add_node(origen)
            for destino, costo in destinos.items():
                grafo.add_edge(origen, destino, weight=costo)
        esp = espacio_de_ejemplo(ejemplo)
        for inicio in problema.adyacencia:
            for objetivo in problema.adyacencia:
                res = ucs(esp, inicio, objetivo)
                if nx.has_path(grafo, inicio, objetivo):
                    esperado = nx.dijkstra_path_length(grafo, inicio, objetivo)
                    assert res.costo == esperado, (ejemplo, inicio, objetivo)
                else:
                    assert res.encontrada is False, (ejemplo, inicio, objetivo)


# --- costos negativos: nunca se cuelga (ruling R) ---


def test_ciclo_negativo_no_se_cuelga_y_lo_dice():
    esp = espacio_grafo_con_costos(CICLO_NEGATIVO)
    inicio = time.perf_counter()
    with con_limite(5):
        res = ucs(esp, "A", "C")
    assert time.perf_counter() - inicio < 1
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.notas == [NOTA_NEGATIVO.format(origen="A", destino="B", costo=-1)]
    # Cortó al generar la arista, antes de expandir A: no se afirma que no exista ruta.
    assert NOTA_SIN_RUTA not in res.notas
    assert res.orden_expansion == [] and res.pasos == []
    assert res.expansiones == 0
    assert res.generados == 1


def test_arista_negativa_corta_pero_conserva_los_pasos_ya_registrados():
    esp = espacio_grafo_con_costos({"A": {"B": 1}, "B": {"C": -2.5}, "C": {"A": 1}})
    res = ucs(esp, "A", "C")
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.notas == [NOTA_NEGATIVO.format(origen="B", destino="C", costo="-2.5")]
    assert res.orden_expansion == ["A"]  # B no llegó a expandirse
    assert [paso.actual for paso in res.pasos] == ["A"]
    assert res.expansiones == 1
    assert res.generados == 2  # A y B; no se empujó nada de la expansión de B

    sin_pasos = ucs(esp, "A", "C", registrar=False)
    assert dataclasses.replace(res, pasos=[]) == sin_pasos


def test_la_nota_de_costo_negativo_usa_los_nombres_de_estado():
    esp = espacio_grafo_con_costos({"Ñandú": {"con espacio": -1}, "con espacio": {}})
    res = ucs(esp, "Ñandú", "con espacio")
    assert res.notas == [
        "UCS requiere costos no negativos: la arista Ñandú → con espacio cuesta -1"
    ]


def test_una_arista_negativa_que_no_se_genera_no_detiene_la_busqueda():
    # La detección es al generar la arista: en un tramo al que la búsqueda no llega,
    # un costo negativo no cambia nada. (La interfaz, aparte, no ofrece UCS con negativos.)
    esp = espacio_grafo_con_costos({"A": {"B": 1}, "B": {}, "X": {"Y": -1}, "Y": {}})
    res = ucs(esp, "A", "B")
    assert res.encontrada is True and res.costo == 1.0
    assert res.notas == []


def test_nunca_se_cuelga_con_ningun_costo():
    costos = [-2, -1, 0, 0, 1, 2, 3, float("nan"), float("inf"), float("-inf")]
    nodos = [f"N{i}" for i in range(6)]
    for semilla in range(300):
        azar = random.Random(semilla)
        adyacencia = {
            origen: {
                destino: azar.choice(costos)
                for destino in nodos
                if destino != origen and azar.random() < 0.5
            }
            for origen in nodos
        }
        with con_limite(5):
            res = ucs(espacio_grafo_con_costos(adyacencia), nodos[0], nodos[-1])
        donde = f"semilla {semilla}"
        if res.encontrada:
            assert res.ruta[0] == nodos[0] and res.ruta[-1] == nodos[-1], donde
            assert res.costo is not None and res.costo >= 0, donde
        else:
            assert res.ruta is None and res.costo is None, donde
            assert res.notas, donde
        # Con costos válidos cada nodo se expande una sola vez; con otros, se corta antes.
        assert len(res.orden_expansion) == len(set(res.orden_expansion)), donde
        assert res.expansiones == len(res.orden_expansion) <= len(nodos), donde


def test_un_costo_que_no_es_un_numero_tambien_corta():
    esp = espacio_grafo_con_costos({"A": {"B": float("nan")}, "B": {}})
    res = ucs(esp, "A", "B")
    assert res.encontrada is False
    assert res.notas == [NOTA_NEGATIVO.format(origen="A", destino="B", costo="nan")]


# --- la tabla coincide con la del notebook de clase ---


@pytest.mark.parametrize("inicio, objetivo", [("A", "H"), ("B", "G"), ("D", "F")])
def test_tabla_igual_a_clase(inicio, objetivo):
    grafo = json.loads((EJEMPLOS / "grafo_costos.json").read_text(encoding="utf-8"))
    esp = espacio_de_ejemplo("grafo_costos.json")
    res = ucs(esp, inicio, objetivo)
    tabla, _ = pasos_a_dataframe(res, esp)
    filas_clase = ucs_clase(inicio, objetivo, grafo)

    # Las entradas ignoradas no son filas: una fila por nodo procesado, igual que en clase.
    assert len(tabla) == len(filas_clase)
    for i, esperada in enumerate(filas_clase):
        obtenida = tabla.iloc[i]
        # La fila del objetivo solo se compara hasta extraer: el notebook sale antes de expandir.
        # "Mejoras" es el contenido del notebook; la columna del manual lo lleva con el padre.
        columnas = ["Paso", "Frontera (g, nodo)", "Nodo extraído", "Padre", "g"]
        if esperada["Nodo extraído"] != objetivo:
            columnas += [
                "Vecinos con nuevo costo",
                "Actualización de costos y padres",
                "Mejores costos",
            ]
        for columna in columnas:
            esperado = esperada[columna]
            if columna == "Padre" and esperado is None:  # el inicio no tiene padre: se muestra "—"
                esperado = "—"
            assert obtenida[columna] == esperado, f"fila {i}, columna {columna}"
    assert filas_clase[-1]["Nodo extraído"] == objetivo
    assert tabla.iloc[-1]["Nodo extraído"] == objetivo
    # Las notas son los "Entrada ignorada" que el notebook imprime.
    assert res.notas == [nota for fila in filas_clase for nota in fila["Ignoradas"]]


def test_tabla_igual_a_clase_en_todos_los_pares_del_grafo_de_clase():
    grafo = json.loads((EJEMPLOS / "grafo_costos.json").read_text(encoding="utf-8"))
    esp = espacio_de_ejemplo("grafo_costos.json")
    for inicio in grafo:
        for objetivo in grafo:
            res = ucs(esp, inicio, objetivo)
            tabla, _ = pasos_a_dataframe(res, esp)
            filas = ucs_clase(inicio, objetivo, grafo)
            assert tabla["Nodo extraído"].tolist() == [f["Nodo extraído"] for f in filas]
            assert tabla["g"].tolist() == [f["g"] for f in filas]
            assert tabla["Frontera (g, nodo)"].tolist() == [f["Frontera (g, nodo)"] for f in filas]
            assert res.notas == [nota for fila in filas for nota in fila["Ignoradas"]]


def test_tabla_igual_a_clase_en_el_laberinto_de_notas():
    # El laberinto convertido en grafo (mismo orden de vecinos) con nombres "(fila, columna)".
    matriz = cargar_ejemplo("laberinto_notas.json").problema.matriz

    def nombre(fila, columna):
        return f"({fila}, {columna})"

    grafo = {}
    for fila, celdas in enumerate(matriz):
        for columna, valor in enumerate(celdas):
            if valor:
                continue
            vecinos = {}
            for d_fila, d_columna in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                f, c = fila + d_fila, columna + d_columna
                if 0 <= f < len(matriz) and 0 <= c < len(matriz[0]) and matriz[f][c] == 0:
                    vecinos[nombre(f, c)] = 1
            grafo[nombre(fila, columna)] = vecinos

    esp = espacio_de_ejemplo("laberinto_notas.json")
    res = ucs(esp, (0, 0), (3, 3))
    tabla, _ = pasos_a_dataframe(res, esp)
    filas = ucs_clase("(0, 0)", "(3, 3)", grafo)
    assert tabla["Nodo extraído"].tolist() == [f["Nodo extraído"] for f in filas]
    assert tabla["g"].tolist() == [f["g"] for f in filas]
    assert tabla["Frontera (g, nodo)"].tolist() == [f["Frontera (g, nodo)"] for f in filas]
    assert res.costo == 6.0 and res.notas == []


# --- registro de algoritmos ---


def test_registro_de_ucs():
    assert "UCS" in ALGORITMOS
    assert ALGORITMOS["UCS"] == Algoritmo("UCS", ucs, False, True)
    assert ALGORITMOS["UCS"].requiere_heuristica is False
    assert ALGORITMOS["UCS"].requiere_costos_no_negativos is True
    # BFS y DFS no usan costos para buscar: con negativos siguen disponibles.
    assert ALGORITMOS["BFS"].requiere_costos_no_negativos is False
    assert ALGORITMOS["DFS"].requiere_costos_no_negativos is False


def test_algoritmo_no_exige_costos_no_negativos_por_defecto():
    assert Algoritmo("X", ucs, False).requiere_costos_no_negativos is False


def test_el_registro_ejecuta_el_algoritmo():
    algoritmo = ALGORITMOS["UCS"]
    res = algoritmo.funcion(espacio_de_ejemplo("grafo_costos.json"), "A", "H", registrar=False)
    assert res.algoritmo == algoritmo.nombre
    assert res.ruta == ["A", "C", "F", "H"]


def test_sin_costos_la_ruta_es_la_de_menos_pasos():
    esp = espacio_grafo({"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []})
    res = ucs(esp, "A", "D")
    assert res.ruta == ["A", "B", "D"]
    assert res.costo == 2.0


def test_cadena_de_2000_nodos_con_registro_completo():
    # El límite de nodos de la aplicación: cada paso guarda su mapa de mejores costos.
    n = 2000
    adyacencia = {f"N{i}": ({f"N{i + 1}": 1} if i < n - 1 else {}) for i in range(n)}
    with con_limite(30):
        res = ucs(espacio_grafo_con_costos(adyacencia), "N0", f"N{n - 1}")
    assert res.encontrada is True
    assert res.costo == float(n - 1)
    assert res.expansiones == n and len(res.pasos) == n
    assert len(res.pasos[-1].extra["mejor_costo"]) == n


# --- tope de pasos registrados ---


def test_el_prefijo_de_las_entradas_ignoradas_es_el_de_las_notas():
    res = ucs(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    assert PREFIJO_ENTRADA_IGNORADA == "Entrada ignorada"
    assert all(nota.startswith(f"{PREFIJO_ENTRADA_IGNORADA}: ") for nota in res.notas)


def test_con_tope_la_nota_del_tope_va_antes_de_las_entradas_ignoradas_sin_reordenarlas(
    monkeypatch,
):
    esp = espacio_de_ejemplo("grafo_costos.json")
    completo = ucs(esp, "A", "H")
    assert completo.notas == ["Entrada ignorada: E con costo 9", "Entrada ignorada: G con costo 9"]
    con_tope(monkeypatch, 3)
    res = ucs(esp, "A", "H")
    assert res.notas == [
        f"Solo se registraron los primeros 3 pasos de {completo.expansiones}; "
        "el algoritmo corrió completo.",
        "Entrada ignorada: E con costo 9",
        "Entrada ignorada: G con costo 9",
    ]
    assert res.notas[0].startswith(PREFIJO_TOPE_DE_PASOS)
    # Las entradas ignoradas siguen sin ser pasos ni consumir iteración.
    assert [paso.iteracion for paso in res.pasos] == [0, 1, 2]
    assert res.pasos == completo.pasos[:3]
    assert res.ruta == completo.ruta and res.costo == completo.costo


def test_con_tope_sin_ruta_el_orden_es_tope_ignoradas_sin_ruta(monkeypatch):
    esp = espacio_grafo_con_costos({"A": {"B": 5, "C": 1}, "C": {"B": 1}, "B": {}, "Z": {}})
    con_tope(monkeypatch, 2)
    res = ucs(esp, "A", "Z")
    assert res.notas == [
        "Solo se registraron los primeros 2 pasos de 3; el algoritmo corrió completo.",
        "Entrada ignorada: B con costo 5",
        NOTA_SIN_RUTA,
    ]
    assert res.orden_expansion == ["A", "C", "B"] and len(res.pasos) == 2


def test_con_tope_una_arista_negativa_corta_y_conserva_las_notas_en_orden(monkeypatch):
    # B se mejora (5 -> 2) y su entrada con costo 5 se ignora antes de que D (costo 6)
    # llegue a generar la arista negativa: notas completas = [ignorada, corte]. La del tope
    # va antes de ambas, sin reordenarlas.
    esp = espacio_grafo_con_costos(
        {"A": {"B": 5, "C": 1}, "C": {"B": 1, "D": 5}, "B": {}, "D": {"E": -1}, "E": {}}
    )
    completo = ucs(esp, "A", "E")
    assert completo.notas == [
        "Entrada ignorada: B con costo 5",
        NOTA_NEGATIVO.format(origen="D", destino="E", costo=-1),
    ]
    assert completo.encontrada is False and NOTA_SIN_RUTA not in completo.notas
    con_tope(monkeypatch, 1)
    res = ucs(esp, "A", "E")
    assert res.notas[0] == (
        "Solo se registraron los primeros 1 pasos de 3; el algoritmo corrió completo."
    )
    assert res.notas[1:] == completo.notas
    assert len(res.pasos) == 1
    assert res.orden_expansion == completo.orden_expansion == ["A", "C", "B"]
    assert NOTA_SIN_RUTA not in res.notas


def test_con_tope_y_corte_sin_entradas_ignoradas_la_nota_del_tope_va_al_final(monkeypatch):
    # Sin ninguna entrada ignorada antes, la del tope se queda después de la nota del corte
    # (las notas propias del algoritmo van primero) y tampoco aparece ``NOTA_SIN_RUTA``.
    esp = espacio_grafo_con_costos(
        {"A": {"B": 5, "C": 1}, "C": {"B": 1, "D": 1}, "B": {"E": 1}, "D": {"E": -1}, "E": {}}
    )
    completo = ucs(esp, "A", "E")
    assert completo.notas == [NOTA_NEGATIVO.format(origen="D", destino="E", costo=-1)]
    con_tope(monkeypatch, 1)
    res = ucs(esp, "A", "E")
    assert res.notas == [
        *completo.notas,
        "Solo se registraron los primeros 1 pasos de 3; el algoritmo corrió completo.",
    ]
    assert len(res.pasos) == 1 and res.encontrada is False


def test_con_tope_justo_en_el_limite_no_hay_nota(monkeypatch):
    esp = espacio_de_ejemplo("grafo_costos.json")
    completo = ucs(esp, "A", "H")
    con_tope(monkeypatch, completo.expansiones)
    assert ucs(esp, "A", "H") == completo


def test_con_tope_no_se_arman_las_copias_de_los_pasos_omitidos(monkeypatch):
    # Pasado el tope no se arma ningún Paso: ni las listas ni la copia de ``mejor_costo``.
    # Se cuenta cuántas veces se construye un Paso.
    construidos = []
    original = Paso.__init__

    def contando(self, *args, **kwargs):
        construidos.append(1)
        original(self, *args, **kwargs)

    monkeypatch.setattr(Paso, "__init__", contando)
    con_tope(monkeypatch, 3)
    esp = espacio_laberinto([[0] * 6 for _ in range(6)])
    res = ucs(esp, (0, 0), (5, 5))
    assert res.expansiones > 3
    assert len(res.pasos) == 3
    assert len(construidos) == 3


# El grafo ponderado del manual §4.2.
GRAFO_MANUAL = {"A": {"B": 2, "C": 4}, "B": {"A": 2, "D": 3}, "C": {"A": 4, "D": 1}, "D": {"B": 3, "C": 1}}


def test_actualizacion_de_padres_ucs():
    esp = espacio_grafo_con_costos(GRAFO_MANUAL)
    res = ucs(esp, "B", "C")
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Nodo extraído"].tolist() == ["B", "A", "D", "C"]
    assert tabla["Padre"].tolist() == ["—", "B", "B", "D"]
    # C se descubre con 6 (por A) y baja a 4 cuando D lo alcanza: cambia de padre.
    assert tabla["Actualización de costos y padres"].tolist() == [
        "A: 2 (padre B), D: 3 (padre B)",
        "C: 6 (padre A)",
        "C: 6 → 4 (padre A → D)",
        "",
    ]
    assert res.ruta == ["B", "D", "C"] and res.costo == 4.0
    assert res.pasos[2].extra["padre"] == "B"


def test_el_padre_de_cada_fila_es_el_de_la_ruta_final():
    esp = espacio_de_ejemplo("grafo_costos.json")
    res = ucs(esp, "A", "H")
    tabla, _ = pasos_a_dataframe(res, esp)
    padres = dict(zip(tabla["Nodo extraído"], tabla["Padre"]))
    assert padres["A"] == "—"
    for anterior, siguiente in zip(res.ruta, res.ruta[1:]):
        assert padres[siguiente] == anterior
