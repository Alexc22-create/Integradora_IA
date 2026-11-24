"""Pruebas de Greedy Best-First (búsqueda voraz) y de su registro.

Los casos límite que comparten todos los algoritmos (laberintos mínimos, extremos
inválidos en un laberinto, el tope de pasos, un laberinto libre de 100 x 100) están en
``test_casos_limite_busqueda.py``: ahí Greedy corre sobre laberintos, que siempre
tienen distancia Manhattan. Los grafos de este archivo declaran su heurística con
``espacio_grafo_con_heuristica``.
"""
import dataclasses
import importlib
import math
import random
import time
import tracemalloc

import networkx as nx
import pyarrow as pa
import pytest

from integradora.busqueda import ALGORITMOS, Algoritmo
from integradora.busqueda.greedy import greedy
from integradora.busqueda.resultado import (
    COLUMNAS_POR_ALGORITMO,
    MAX_PASOS_REGISTRADOS,
    NOTA_SIN_RUTA,
    PREFIJO_ENTRADA_IGNORADA,
    PREFIJO_TOPE_DE_PASOS,
    Paso,
    costo_de_ruta,
    pasos_a_dataframe,
)
from integradora.datos.cargador import cargar_ejemplo
from tests.utiles import (
    PREFIJO_SIN_H,
    con_limite,
    con_tope,
    espacio_de_ejemplo,
    espacio_grafo,
    espacio_grafo_con_heuristica,
    espacio_laberinto,
    nota_del_tope,
    nota_objetivo_sin_h,
)

# ``integradora.busqueda.greedy`` es la función (el paquete la importa con ese nombre): el
# módulo se pide por su ruta.
MODULO_GREEDY = importlib.import_module("integradora.busqueda.greedy")

COLUMNAS_GREEDY = [
    "Paso",
    "Frontera antes",
    "Nodo expandido",
    "Padre",
    "h",
    "Vecinos",
    "Agregados",
    "Frontera después",
    "Visitados",
]
NOTA_OBJETIVO_SIN_H = nota_objetivo_sin_h("Z")

# Un nodo (D) que entra dos veces a la frontera antes de expandirse, y un objetivo (Z) al
# que no se llega: la entrada repetida de D se extrae y se ignora.
#   A → B, C · B → D · C → D · D → E
ADYACENCIA_CON_REPETIDA = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": ["E"], "E": [], "Z": []}
H_CON_REPETIDA = {"A": 9, "B": 2, "C": 3, "D": 5, "E": 4, "Z": 0}


def _con_repetida(**quitar_h: object):
    """El grafo de ``ADYACENCIA_CON_REPETIDA`` (objetivo Z), sin la h de los nodos dados."""
    valores = {n: h for n, h in H_CON_REPETIDA.items() if n not in quitar_h}
    return espacio_grafo_con_heuristica(ADYACENCIA_CON_REPETIDA, "Z", valores)


def _ignoradas(res) -> list[str]:
    return [nota for nota in res.notas if nota.startswith(PREFIJO_ENTRADA_IGNORADA)]


# --- grafo de clase (grafo_extendido.json, A → H) ---


def test_golden():
    res = greedy(espacio_de_ejemplo("grafo_extendido.json"), "A", "H")
    assert res.algoritmo == "Greedy"
    assert res.encontrada is True
    assert res.ruta == ["A", "C", "F", "H"]
    assert res.costo == 9.0
    assert res.orden_expansion == ["A", "C", "F", "H"]
    assert res.expansiones == 4
    # A (el inicio); B y C; E y F; H.
    assert res.generados == 6
    assert res.tiempo_s is None
    assert res.notas == []


def test_exige_heuristica():
    # grafo_costos.json no declara ninguna h; grafo_extendido.json la declara hacia H, no hacia G.
    with pytest.raises(ValueError, match="heurística"):
        greedy(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    with pytest.raises(ValueError, match="heurística"):
        greedy(espacio_de_ejemplo("grafo_extendido.json"), "A", "G")
    # También con registrar=False: la exigencia no depende de armar la tabla.
    with pytest.raises(ValueError, match="heurística"):
        greedy(espacio_de_ejemplo("grafo_costos.json"), "A", "H", registrar=False)


def test_laberinto():
    problema = cargar_ejemplo("laberinto_clase.json").problema
    esp = espacio_de_ejemplo("laberinto_clase.json")
    res = greedy(esp, problema.inicio, problema.objetivo)
    assert res.encontrada is True
    assert res.ruta[0] == (0, 0) and res.ruta[-1] == (9, 11)
    # Cada paso de la ruta es un movimiento legal a una celda libre, sin repetir celdas.
    for origen, destino in zip(res.ruta, res.ruta[1:]):
        assert destino in [vecino for vecino, _costo in esp.vecinos(origen)]
    assert len(set(res.ruta)) == len(res.ruta)
    assert res.costo == float(len(res.ruta) - 1) == costo_de_ruta(esp, res.ruta)
    assert res.expansiones == len(res.orden_expansion) == len(res.pasos)


# --- extremos inválidos y heurística: el orden de las comprobaciones ---


def test_extremo_invalido_da_un_resultado_limpio_aunque_no_haya_heuristica():
    esp = espacio_de_ejemplo("grafo_costos.json")  # sin h: con extremos válidos lanzaría
    for inicio, objetivo, malos in [
        ("Z", "H", [("inicio", "Z")]),
        ("A", "Z", [("objetivo", "Z")]),
        ("Y", "Z", [("inicio", "Y"), ("objetivo", "Z")]),
    ]:
        res = greedy(esp, inicio, objetivo)
        assert res.algoritmo == "Greedy"
        assert res.encontrada is False
        assert res.ruta is None and res.costo is None
        assert res.orden_expansion == [] and res.pasos == []
        assert res.expansiones == 0 and res.generados == 0
        assert len(res.notas) == len(malos)
        for nota, (rol, texto) in zip(res.notas, malos):
            assert nota.startswith(f"El {rol} {texto} no es un estado del problema")


def test_extremo_invalido_con_heuristica_hacia_otro_objetivo_no_lanza():
    # grafo_extendido.json tiene h hacia H; un objetivo que no existe no es un ValueError.
    res = greedy(espacio_de_ejemplo("grafo_extendido.json"), "A", "Z")
    assert res.encontrada is False
    assert len(res.notas) == 1 and res.notas[0].startswith("El objetivo Z no es un estado")


def test_solo_los_extremos_validos_sin_heuristica_lanzan():
    esp = espacio_de_ejemplo("grafo_costos.json")
    with pytest.raises(ValueError, match="heurística"):
        greedy(esp, "A", "H")
    with pytest.raises(ValueError, match="heurística"):
        greedy(esp, "C", "C")  # inicio igual a objetivo tampoco se salva


def test_el_mensaje_de_la_falta_de_heuristica_nombra_el_objetivo():
    with pytest.raises(ValueError) as error:
        greedy(espacio_de_ejemplo("grafo_extendido.json"), "A", "G")
    assert "G" in str(error.value) and "heurística" in str(error.value)


# --- entradas ignoradas, vecinos cerrados y padre de la entrada extraída ---


def test_un_nodo_que_entra_dos_veces_genera_una_entrada_ignorada():
    res = greedy(_con_repetida(), "A", "Z")
    assert res.encontrada is False
    assert res.orden_expansion == ["A", "B", "C", "D", "E"]
    assert res.expansiones == 5
    # A; B y C; D (desde B); D (desde C); E.
    assert res.generados == 6
    assert res.notas == ["Entrada ignorada: D con h 5 (desde C)", NOTA_SIN_RUTA]
    assert _ignoradas(res) == ["Entrada ignorada: D con h 5 (desde C)"]


def test_las_entradas_ignoradas_no_son_filas_ni_consumen_iteracion():
    esp = _con_repetida()
    res = greedy(esp, "A", "Z")
    assert [paso.iteracion for paso in res.pasos] == [0, 1, 2, 3, 4]
    assert [paso.actual for paso in res.pasos] == res.orden_expansion
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Paso"].tolist() == [0, 1, 2, 3, 4]
    assert len(tabla) == res.expansiones


def test_la_entrada_repetida_se_ve_en_la_frontera_hasta_que_se_extrae():
    esp = _con_repetida()
    tabla, _ = pasos_a_dataframe(greedy(esp, "A", "Z"), esp)
    c, d, e = tabla.iloc[2], tabla.iloc[3], tabla.iloc[4]
    # C ve a D, que no está cerrado aunque ya esté en la frontera (desde B): se agrega otra vez.
    assert c["Nodo expandido"] == "C"
    assert c["Agregados"] == "[D]"
    assert c["Frontera después"] == "[(5, D), (5, D)]"
    # D se expande una sola vez; la entrada que queda (desde C) espera hasta ignorarse.
    assert d["Frontera antes"] == "[(5, D), (5, D)]"
    assert d["Frontera después"] == "[(4, E), (5, D)]"
    assert e["Frontera después"] == "[(5, D)]"


def test_la_nota_de_entrada_ignorada_muestra_h_infinita_con_su_simbolo():
    # D sin h: se trata como infinita y su entrada repetida se ignora con "h ∞".
    res = greedy(_con_repetida(D=None), "A", "Z")
    assert _ignoradas(res) == ["Entrada ignorada: D con h ∞ (desde C)"]


def test_los_vecinos_cerrados_no_entran_a_la_frontera():
    # A ↔ B, B → C, C → A: B y C ven a A (ya expandido) y no lo vuelven a meter.
    esp = espacio_grafo_con_heuristica(
        {"A": ["B"], "B": ["A", "C"], "C": ["A"], "Z": []}, "Z", {"A": 3, "B": 2, "C": 1, "Z": 0}
    )
    res = greedy(esp, "A", "Z")
    assert res.orden_expansion == ["A", "B", "C"]
    assert res.generados == 3  # A, B y C: ninguna entrada de más
    assert res.notas == [NOTA_SIN_RUTA]  # y, sin entradas repetidas, nada que ignorar
    assert [paso.vecinos for paso in res.pasos] == [["B"], ["A", "C"], ["A"]]
    assert [paso.agregados for paso in res.pasos] == [["B"], ["C"], []]
    assert [paso.frontera_despues for paso in res.pasos] == [[(2.0, "B")], [(1.0, "C")], []]


def test_los_vecinos_cerrados_del_ejemplo_no_se_agregan():
    esp = espacio_de_ejemplo("grafo_extendido.json")
    res = greedy(esp, "A", "H")
    c = res.pasos[1]
    assert c.actual == "C"
    assert c.vecinos == ["A", "E", "F"]
    assert c.agregados == ["E", "F"]  # A ya está expandido
    f = res.pasos[2]
    assert f.vecinos == ["C", "H"] and f.agregados == ["H"]
    assert sum(len(paso.agregados) for paso in res.pasos) + 1 == res.generados


def test_el_padre_es_el_de_la_entrada_extraida_no_el_primero_ni_el_ultimo_que_la_empujo():
    # D entra desde E, desde B y desde C (en ese orden, por sus h). A igual (h, D) sale la
    # entrada de menor padre: B, que no es ni la primera ni la última que se empujó.
    esp = espacio_grafo_con_heuristica(
        {"S": ["B", "C", "E"], "B": ["D"], "C": ["D"], "E": ["D"], "D": ["G"], "G": []},
        "G",
        {"S": 9, "E": 1, "B": 2, "C": 3, "D": 5, "G": 0},
    )
    res = greedy(esp, "S", "G")
    assert res.orden_expansion == ["S", "E", "B", "C", "D", "G"]
    assert res.ruta == ["S", "B", "D", "G"]
    assert res.costo == 3.0
    assert res.generados == 8
    # Las otras dos entradas de D siguen en la frontera cuando se extrae el objetivo.
    assert res.pasos[-1].frontera_antes == [(0.0, "G"), (5.0, "D"), (5.0, "D")]
    assert _ignoradas(res) == []


# --- desempate ---


def test_desempate_por_nombre_del_nodo():
    # C está antes que B en el grafo, pero a igual h sale primero B.
    esp = espacio_grafo_con_heuristica(
        {"A": ["C", "B"], "B": ["D"], "C": ["D"], "D": []}, "D", {"A": 3, "B": 2, "C": 2, "D": 0}
    )
    res = greedy(esp, "A", "D")
    assert res.orden_expansion == ["A", "B", "D"]
    assert res.ruta == ["A", "B", "D"]
    assert res.generados == 4  # A, C, B y D


def test_desempate_en_laberinto_por_fila_y_columna():
    # Los movimientos son arriba, abajo, izquierda, derecha, pero a igual h la cola
    # ordena las celdas por (fila, columna): (0, 1) antes que (1, 0).
    res = greedy(espacio_laberinto([[0, 0, 0]] * 3), (1, 1), (0, 0))
    assert res.orden_expansion == [(1, 1), (0, 1), (0, 0)]
    assert res.ruta == [(1, 1), (0, 1), (0, 0)]
    assert res.costo == 2.0
    assert res.generados == 7


def test_greedy_sigue_a_h_aunque_no_sea_la_ruta_de_menor_costo():
    # A → B cuesta 1 y B → G cuesta 10; A → C → G cuesta 2 + 2. Con h(B) < h(C), Greedy
    # elige B y paga 11.
    esp = espacio_grafo_con_heuristica(
        {"A": {"B": 1, "C": 2}, "B": {"G": 10}, "C": {"G": 2}, "G": {}},
        "G",
        {"A": 5, "B": 1, "C": 3, "G": 0},
    )
    res = greedy(esp, "A", "G")
    assert res.ruta == ["A", "B", "G"]
    assert res.costo == 11.0


# --- heurística parcial: un nodo sin h declarada vale infinito ---


def _grafo_parcial(sin_h: int):
    """A → N1..Nk y N1 → Z; solo A y Z declaran h. El objetivo es Z."""
    ninguno = [f"N{i}" for i in range(1, sin_h + 1)]
    return espacio_grafo_con_heuristica(
        {"A": ninguno, "N1": ["Z"], "Z": [], **{n: [] for n in ninguno[1:]}},
        "Z",
        {"A": 8, "Z": 0},
    )


def _notas_sin_h(res) -> list[str]:
    return [nota for nota in res.notas if nota.startswith("Sin h declarada")]


def test_un_nodo_sin_h_corre_y_se_trata_como_infinito():
    res = greedy(_grafo_parcial(2), "A", "Z")
    assert res.encontrada is True
    assert res.ruta == ["A", "N1", "Z"]
    assert res.costo == 2.0
    # N1 y N2 valen ∞: se desempatan por nombre, y Z (h = 0) sale en cuanto entra.
    assert res.orden_expansion == ["A", "N1", "Z"]
    assert res.notas == [PREFIJO_SIN_H + "N1, N2"]
    assert res.pasos[1].extra["h"] == math.inf


@pytest.mark.parametrize(
    "cuantos, texto",
    [
        (1, "N1"),
        (2, "N1, N2"),
        (5, "N1, N2, N3, N4, N5"),
        (6, "N1, N2, N3, N4, N5 y 1 más"),
        (9, "N1, N2, N3, N4, N5 y 4 más"),
    ],
)
def test_la_nota_de_h_ausente_es_una_sola_y_acotada(cuantos, texto):
    res = greedy(_grafo_parcial(cuantos), "A", "Z")
    assert res.encontrada is True
    assert res.notas == [PREFIJO_SIN_H + texto]
    assert len(_notas_sin_h(res)) == 1


def test_la_nota_de_h_ausente_lista_los_nombres_por_orden_de_aparicion():
    # El inicio es el primero que se evalúa; después, los vecinos en el orden del grafo
    # (no el alfabético): Q antes que B. El objetivo Z declara h y no aparece.
    esp = espacio_grafo_con_heuristica(
        {"A": ["Q", "B"], "Q": ["Z"], "B": [], "Z": []}, "Z", {"Z": 0}
    )
    res = greedy(esp, "A", "Z")
    assert res.notas == [PREFIJO_SIN_H + "A, Q, B"]
    assert res.ruta == ["A", "Q", "Z"]


def test_la_nota_de_h_ausente_no_incluye_nodos_que_la_busqueda_no_toca():
    esp = espacio_grafo_con_heuristica(
        {"A": ["Z"], "Z": [], "X": ["Y"], "Y": []}, "Z", {"A": 1, "Z": 0}
    )
    res = greedy(esp, "A", "Z")
    assert res.notas == []  # X e Y no tienen h, pero no se llegan a evaluar


def test_la_tabla_muestra_el_simbolo_de_infinito_y_se_serializa_con_arrow():
    esp = _grafo_parcial(2)
    tabla, _ = pasos_a_dataframe(greedy(esp, "A", "Z"), esp)
    assert list(tabla.columns) == COLUMNAS_GREEDY
    assert tabla["h"].notna().any()
    # Una columna con un ∞ pasa entera a texto (con floats y textos mezclados Arrow falla).
    assert tabla["h"].tolist() == ["8", "∞", "0"]
    assert tabla.iloc[0]["Frontera después"] == "[(∞, N1), (∞, N2)]"
    fila = tabla.iloc[1]
    assert fila["Nodo expandido"] == "N1"
    assert fila["Frontera antes"] == "[(∞, N1), (∞, N2)]"
    assert fila["Frontera después"] == "[(0, Z), (∞, N2)]"
    pa.Table.from_pandas(tabla)  # no debe lanzar


def test_si_ningun_nodo_expandido_vale_infinito_la_columna_h_sigue_siendo_numerica():
    # El nodo sin h entra a la frontera pero nunca se expande: la columna no tiene ∞.
    esp = espacio_grafo_con_heuristica({"A": ["B", "Z"], "B": [], "Z": []}, "Z", {"A": 3, "Z": 0})
    res = greedy(esp, "A", "Z")
    assert res.notas == [PREFIJO_SIN_H + "B"]
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["h"].dtype == float and tabla["h"].tolist() == [3.0, 0.0]


def test_el_inicio_sin_h_encabeza_la_nota_y_se_expande_primero():
    esp = espacio_grafo_con_heuristica({"A": ["B"], "B": ["Z"], "Z": []}, "Z", {"B": 1, "Z": 0})
    res = greedy(esp, "A", "Z")
    assert res.notas == [PREFIJO_SIN_H + "A"]
    assert res.ruta == ["A", "B", "Z"]
    assert res.pasos[0].extra["h"] == math.inf


def test_el_objetivo_sin_h_vale_cero_y_sale_primero_con_su_nota():
    # h(objetivo, objetivo) = 0 por definición: sin h declarada el objetivo no vale ∞ (saldría
    # el último), vale 0 y se extrae en cuanto entra a la frontera. Antes valía ∞.
    esp = espacio_grafo_con_heuristica(
        {"A": ["B", "Z"], "B": ["C"], "C": [], "Z": []}, "Z", {"A": 3, "B": 1, "C": 2}
    )
    res = greedy(esp, "A", "Z")
    assert res.encontrada is True
    assert res.ruta == ["A", "Z"] and res.costo == 1.0
    assert res.orden_expansion == ["A", "Z"]
    assert res.generados == 3  # A, B y Z
    assert res.notas == [NOTA_OBJETIVO_SIN_H]
    assert res.pasos[-1].extra["h"] == 0.0 and res.pasos[-1].frontera_antes == [(0.0, "Z"), (1.0, "B")]


def test_el_objetivo_sin_h_no_cuenta_entre_los_nodos_sin_h_y_su_nota_va_primero():
    # A (el inicio) y Q no declaran h: ∞. El objetivo Z tampoco, pero vale 0 y tiene su nota.
    esp = espacio_grafo_con_heuristica({"A": ["Q", "Z"], "Q": [], "Z": []}, "Z", {})
    res = greedy(esp, "A", "Z")
    assert res.ruta == ["A", "Z"]
    assert res.orden_expansion == ["A", "Z"]
    assert res.notas == [NOTA_OBJETIVO_SIN_H, PREFIJO_SIN_H + "A, Q"]


# --- orden final de las notas ---


def test_orden_de_las_notas_sin_h_tope_ignoradas_y_sin_ruta(monkeypatch):
    # E sin h: A, B, C, D (desde B) y, antes que E (∞), la entrada repetida de D (desde C).
    esp = _con_repetida(E=None)
    completo = greedy(esp, "A", "Z")
    assert completo.notas == [
        PREFIJO_SIN_H + "E",
        "Entrada ignorada: D con h 5 (desde C)",
        NOTA_SIN_RUTA,
    ]
    assert completo.orden_expansion == ["A", "B", "C", "D", "E"]

    con_tope(monkeypatch, 2)
    res = greedy(esp, "A", "Z")
    assert res.notas == [
        PREFIJO_SIN_H + "E",
        nota_del_tope(2, 5),
        "Entrada ignorada: D con h 5 (desde C)",
        NOTA_SIN_RUTA,
    ]
    assert res.notas[1].startswith(PREFIJO_TOPE_DE_PASOS)


def test_orden_de_las_notas_con_el_objetivo_sin_h_al_principio(monkeypatch):
    # A → B, C, Q · B → D · C → D · D → E → Z. Z (el objetivo) y Q no declaran h. Q queda en la
    # frontera con ∞; la entrada repetida de D (desde C) se ignora antes de llegar a Z.
    esp = espacio_grafo_con_heuristica(
        {"A": ["B", "C", "Q"], "B": ["D"], "C": ["D"], "D": ["E"], "E": ["Z"], "Q": [], "Z": []},
        "Z",
        {"A": 9, "B": 2, "C": 3, "D": 5, "E": 6},
    )
    completo = greedy(esp, "A", "Z")
    assert completo.orden_expansion == ["A", "B", "C", "D", "E", "Z"]
    assert completo.notas == [
        NOTA_OBJETIVO_SIN_H,
        PREFIJO_SIN_H + "Q",
        "Entrada ignorada: D con h 5 (desde C)",
    ]

    con_tope(monkeypatch, 2)
    res = greedy(esp, "A", "Z")
    assert res.notas == [
        NOTA_OBJETIVO_SIN_H,
        PREFIJO_SIN_H + "Q",
        nota_del_tope(2, 6),
        "Entrada ignorada: D con h 5 (desde C)",
    ]


def test_con_tope_y_sin_entradas_ignoradas_la_nota_del_tope_va_despues_de_la_de_h(monkeypatch):
    con_tope(monkeypatch, 1)
    res = greedy(_grafo_parcial(2), "A", "Z")
    assert res.encontrada is True
    assert res.notas == [PREFIJO_SIN_H + "N1, N2", nota_del_tope(1, 3)]


# --- sin ruta ---


def test_objetivo_inalcanzable():
    res = greedy(_con_repetida(), "A", "Z")
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.notas[-1] == NOTA_SIN_RUTA
    assert "Z" not in res.orden_expansion
    # La entrada repetida de D sigue en la frontera del último paso y se ignora después.
    assert res.pasos[-1].frontera_despues == [(5.0, "D")]


def test_inicio_igual_objetivo():
    esp = espacio_de_ejemplo("grafo_extendido.json")
    res = greedy(esp, "H", "H")
    assert res.encontrada is True
    assert res.ruta == ["H"] and res.costo == 0.0
    assert res.orden_expansion == ["H"]
    assert res.expansiones == 1 and res.generados == 1
    assert len(res.pasos) == 1
    paso = res.pasos[0]
    assert paso.frontera_antes == [(0.0, "H")]
    assert paso.vecinos == [] and paso.agregados == [] and paso.frontera_despues == []
    assert paso.extra == {"h": 0.0, "padre": None}
    assert res.notas == []


# --- tabla ---


def test_columnas_de_greedy():
    assert COLUMNAS_POR_ALGORITMO["Greedy"] == COLUMNAS_GREEDY
    # Cada algoritmo tiene su propia lista.
    assert COLUMNAS_POR_ALGORITMO["Greedy"] is not COLUMNAS_POR_ALGORITMO["BFS"]
    # Las de BFS, con el nodo "expandido" (no "extraído") y la h tras el padre.
    assert COLUMNAS_POR_ALGORITMO["BFS"] == [
        "Nodo extraído" if c == "Nodo expandido" else c for c in COLUMNAS_GREEDY if c != "h"
    ]


def test_tabla():
    esp = espacio_de_ejemplo("grafo_extendido.json")
    tabla, truncada = pasos_a_dataframe(greedy(esp, "A", "H"), esp)
    assert truncada is False
    assert list(tabla.columns) == COLUMNAS_GREEDY
    assert len(tabla) == 4
    # Ninguna columna sale vacía: una errata en la clave de ``extra`` dejaría ``h`` así.
    for columna in COLUMNAS_GREEDY:
        assert tabla[columna].notna().any(), columna
    assert tabla["h"].tolist() == [8.0, 4.0, 2.0, 0.0]
    assert tabla["h"].dtype == float
    assert tabla["Paso"].dtype == int
    assert tabla["Nodo expandido"].tolist() == ["A", "C", "F", "H"]

    # Las dos primeras filas completas, a mano.
    assert tabla.iloc[0].to_dict() == {
        "Paso": 0,
        "Frontera antes": "[(8, A)]",
        "Nodo expandido": "A",
        "Padre": "—",
        "h": 8.0,
        "Vecinos": "[B, C]",
        "Agregados": "[B, C]",
        "Frontera después": "[(4, C), (10, B)]",
        "Visitados": "[A]",
    }
    assert tabla.iloc[1].to_dict() == {
        "Paso": 1,
        "Frontera antes": "[(4, C), (10, B)]",
        "Nodo expandido": "C",
        "Padre": "A",
        "h": 4.0,
        "Vecinos": "[A, E, F]",
        "Agregados": "[E, F]",
        "Frontera después": "[(2, F), (4, E), (10, B)]",
        "Visitados": "[A, C]",
    }
    # La fila del objetivo no expande: sin vecinos, pero con la frontera de antes.
    assert tabla.iloc[3].to_dict() == {
        "Paso": 3,
        "Frontera antes": "[(0, H), (4, E), (10, B)]",
        "Nodo expandido": "H",
        "Padre": "F",
        "h": 0.0,
        "Vecinos": "[]",
        "Agregados": "[]",
        "Frontera después": "[(4, E), (10, B)]",
        "Visitados": "[A, C, F, H]",
    }
    pa.Table.from_pandas(tabla)


def test_tabla_en_laberinto():
    esp = espacio_de_ejemplo("laberinto_notas.json")
    res = greedy(esp, (0, 0), (3, 3))
    assert res.ruta == [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (2, 3), (3, 3)]
    assert res.costo == 6.0 and res.expansiones == 7 and res.generados == 9
    tabla, _ = pasos_a_dataframe(res, esp)
    for columna in COLUMNAS_GREEDY:
        assert tabla[columna].notna().any(), columna
    assert tabla.iloc[0].to_dict() == {
        "Paso": 0,
        "Frontera antes": "[(6, (0, 0))]",
        "Nodo expandido": "(0, 0)",
        "Padre": "—",
        "h": 6.0,
        "Vecinos": "[(0, 1)]",
        "Agregados": "[(0, 1)]",
        "Frontera después": "[(5, (0, 1))]",
        "Visitados": "[(0, 0)]",
    }
    assert tabla.iloc[1]["Vecinos"] == "[(1, 1), (0, 0)]"
    assert tabla.iloc[1]["Agregados"] == "[(1, 1)]"  # (0, 0) está cerrado
    cuarta = tabla.iloc[3]
    assert cuarta["Nodo expandido"] == "(2, 1)"
    assert cuarta["Vecinos"] == "[(1, 1), (2, 0), (2, 2)]"
    assert cuarta["Agregados"] == "[(2, 0), (2, 2)]"
    assert cuarta["Frontera después"] == "[(2, (2, 2)), (4, (2, 0))]"
    pa.Table.from_pandas(tabla)


def test_pasos_en_crudo():
    res = greedy(espacio_de_ejemplo("grafo_extendido.json"), "A", "H")
    primero, segundo = res.pasos[:2]
    assert primero.actual == "A"
    assert primero.frontera_antes == [(8.0, "A")]
    assert primero.vecinos == ["B", "C"]  # estados sueltos, en el orden del grafo
    assert primero.agregados == ["B", "C"]
    assert primero.frontera_despues == [(4.0, "C"), (10.0, "B")]  # (h, nodo), sin el padre
    assert primero.visitados == ["A"]
    assert primero.extra == {"h": 8.0, "padre": None}  # el inicio no tiene padre
    assert segundo.extra == {"h": 4.0, "padre": "A"}
    assert segundo.frontera_antes == primero.frontera_despues
    assert segundo.visitados == ["A", "C"]
    assert res.pasos[-1].visitados == res.orden_expansion


def test_h_y_las_fronteras_son_siempre_floats():
    res = greedy(espacio_de_ejemplo("grafo_extendido.json"), "A", "H")
    for paso in res.pasos:
        assert isinstance(paso.extra["h"], float)
        assert all(isinstance(h, float) for h, _nodo in paso.frontera_antes + paso.frontera_despues)


def test_las_listas_de_un_paso_no_se_comparten_con_la_frontera_viva():
    res = greedy(espacio_de_ejemplo("grafo_extendido.json"), "A", "H")
    for anterior, siguiente in zip(res.pasos, res.pasos[1:]):
        assert anterior.frontera_despues is not siguiente.frontera_antes
        assert anterior.visitados is not siguiente.visitados
    assert res.pasos[0].frontera_antes == [(8.0, "A")]  # no creció después
    assert res.pasos[0].visitados == ["A"]


# --- propiedad: completa y con rutas reales en grafos aleatorios ---


def _grafo_aleatorio(semilla: int):
    """Un grafo de 10 nodos (dirigido o no), con h aleatoria a la que le faltan algunos nodos.

    Devuelve ``(espacio, adyacencia, inicio, objetivo)``; ``adyacencia`` ya incluye las
    aristas de vuelta de un grafo no dirigido.
    """
    azar = random.Random(semilla)
    nodos = [f"N{i}" for i in range(10)]
    probabilidad = azar.uniform(0.05, 0.35)
    dirigido = semilla % 2 == 0
    adyacencia: dict[str, dict[str, float]] = {nodo: {} for nodo in nodos}
    for i, origen in enumerate(nodos):
        for destino in nodos[i + 1:] if not dirigido else nodos:
            if destino != origen and azar.random() < probabilidad:
                costo = azar.randint(0, 9)
                adyacencia[origen][destino] = costo
                if not dirigido:
                    adyacencia[destino][origen] = costo
    inicio, objetivo = azar.choice(nodos), azar.choice(nodos)
    valores = {nodo: azar.randint(0, 20) for nodo in nodos if azar.random() > 0.3}
    esp = espacio_grafo_con_heuristica(adyacencia, objetivo, valores, dirigido=dirigido)
    return esp, adyacencia, inicio, objetivo


def test_propiedad_completa_y_con_rutas_validas():
    for semilla in range(50):
        esp, adyacencia, inicio, objetivo = _grafo_aleatorio(semilla)
        grafo = nx.DiGraph()
        grafo.add_nodes_from(adyacencia)
        for origen, destinos in adyacencia.items():
            for destino, costo in destinos.items():
                grafo.add_edge(origen, destino, weight=costo)
        donde = f"semilla {semilla}, de {inicio} a {objetivo}"

        with con_limite(5):
            res = greedy(esp, inicio, objetivo)

        assert res.encontrada == nx.has_path(grafo, inicio, objetivo), donde
        # Cada nodo se expande a lo sumo una vez; cada expansión mete a lo sumo sus aristas.
        assert len(res.orden_expansion) == len(set(res.orden_expansion)), donde
        assert res.expansiones == len(res.orden_expansion) <= len(adyacencia), donde
        assert 1 <= res.generados <= 1 + grafo.number_of_edges(), donde
        assert [paso.iteracion for paso in res.pasos] == list(range(res.expansiones)), donde
        assert len(_notas_sin_h(res)) <= 1, donde
        if res.encontrada:
            assert res.ruta[0] == inicio and res.ruta[-1] == objetivo, donde
            assert len(set(res.ruta)) == len(res.ruta), donde
            aristas = list(zip(res.ruta, res.ruta[1:]))
            assert all(grafo.has_edge(*arista) for arista in aristas), donde
            assert res.costo == sum(grafo.edges[arista]["weight"] for arista in aristas), donde
            assert res.costo == costo_de_ruta(esp, res.ruta), donde
            assert res.orden_expansion[-1] == objetivo, donde
        else:
            assert res.ruta is None and res.costo is None, donde
            assert res.notas[-1] == NOTA_SIN_RUTA, donde
        # La tabla siempre se arma y se serializa, falte o no la h de algún nodo.
        tabla, _ = pasos_a_dataframe(res, esp)
        assert list(tabla.columns) == COLUMNAS_GREEDY, donde
        pa.Table.from_pandas(tabla)


# --- tope de pasos registrados ---


def test_con_tope_solo_cambian_los_pasos_y_una_nota(monkeypatch):
    esp = espacio_de_ejemplo("grafo_extendido.json")
    completo = greedy(esp, "A", "H")
    con_tope(monkeypatch, 2)
    res = greedy(esp, "A", "H")
    assert res.pasos == completo.pasos[:2]
    assert [paso.iteracion for paso in res.pasos] == [0, 1]
    assert res.notas == [nota_del_tope(2, 4)]
    assert dataclasses.replace(res, pasos=completo.pasos, notas=completo.notas) == completo
    assert res.expansiones == 4 and res.generados == 6


def test_con_tope_las_entradas_ignoradas_siguen_sin_ser_pasos(monkeypatch):
    esp = _con_repetida()
    completo = greedy(esp, "A", "Z")
    con_tope(monkeypatch, 3)
    res = greedy(esp, "A", "Z")
    assert res.pasos == completo.pasos[:3]
    assert res.notas == [nota_del_tope(3, 5), *_ignoradas(completo), NOTA_SIN_RUTA]
    assert dataclasses.replace(res, pasos=completo.pasos, notas=completo.notas) == completo


def test_sin_registrar_solo_omite_los_pasos_pero_conserva_las_notas(monkeypatch):
    esp = _con_repetida(E=None)
    con_pasos = greedy(esp, "A", "Z")
    sin_pasos = greedy(esp, "A", "Z", registrar=False)
    assert con_pasos.pasos != [] and sin_pasos.pasos == []
    assert sin_pasos.notas == con_pasos.notas
    assert dataclasses.replace(con_pasos, pasos=[]) == sin_pasos
    # Con el tope puesto tampoco hay nota del tope si no se piden los pasos.
    con_tope(monkeypatch, 1)
    assert greedy(esp, "A", "Z", registrar=False) == sin_pasos


def test_con_tope_no_se_arma_ningun_paso_ni_copia_de_mas(monkeypatch):
    # Pasado el tope no se construye ningún Paso ni se copia la frontera: ``sorted`` solo se
    # usa para las dos copias (antes y después) de cada paso que sí se guarda.
    construidos = []
    original = Paso.__init__

    def contando(self, *args, **kwargs):
        construidos.append(1)
        original(self, *args, **kwargs)

    llamadas_a_sorted = []

    def sorted_contado(iterable, *args, **kwargs):
        llamadas_a_sorted.append(1)
        return sorted(iterable, *args, **kwargs)

    monkeypatch.setattr(Paso, "__init__", contando)
    monkeypatch.setattr(MODULO_GREEDY, "sorted", sorted_contado, raising=False)
    con_tope(monkeypatch, 3)
    esp = espacio_laberinto([[0] * 6 for _ in range(6)])
    res = greedy(esp, (0, 0), (5, 5))
    assert res.expansiones > 3
    assert len(res.pasos) == 3
    assert len(construidos) == 3
    assert len(llamadas_a_sorted) == 6

    construidos.clear()
    llamadas_a_sorted.clear()
    res = greedy(esp, (0, 0), (5, 5), registrar=False)
    assert res.pasos == [] and construidos == [] and llamadas_a_sorted == []


# --- un laberinto libre de 100 x 100: ni la memoria ni el tiempo se disparan ---

LADO = 100
LIMITE_DE_MEMORIA = 250 * 1024 * 1024  # bytes de pico, medidos con tracemalloc
LIMITE_DE_TIEMPO_S = 10.0


def _verifica_ruta_recta(res) -> None:
    """Greedy con Manhattan baja por la fila 0 y sube por la última columna: 199 celdas."""
    assert res.encontrada is True
    assert len(res.ruta) == 2 * LADO - 1 == 199
    assert res.costo == 198.0
    assert res.ruta[0] == (0, 0) and res.ruta[-1] == (LADO - 1, LADO - 1)
    assert all(
        abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(res.ruta, res.ruta[1:])
    )
    assert res.expansiones == 199
    assert len(res.pasos) == 199 <= MAX_PASOS_REGISTRADOS


def test_laberinto_libre_de_100_por_100_tarda_poco():
    esp = espacio_laberinto([[0] * LADO for _ in range(LADO)])
    inicio = time.perf_counter()
    res = greedy(esp, (0, 0), (LADO - 1, LADO - 1))
    duracion = time.perf_counter() - inicio
    _verifica_ruta_recta(res)
    assert duracion < LIMITE_DE_TIEMPO_S, f"{duracion:.1f} s"


def test_laberinto_libre_de_100_por_100_usa_poca_memoria():
    esp = espacio_laberinto([[0] * LADO for _ in range(LADO)])
    tracemalloc.start()
    try:
        res = greedy(esp, (0, 0), (LADO - 1, LADO - 1))
        _actual, pico = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    _verifica_ruta_recta(res)
    assert pico <= LIMITE_DE_MEMORIA, f"pico de {pico / 1024 / 1024:.0f} MB"


# --- costos negativos: la interfaz excluye Greedy, pero llamado directo termina ---


def test_con_costos_negativos_termina_y_da_una_ruta_valida():
    # Greedy no usa los costos para buscar: cada nodo se expande una vez y siempre termina.
    esp = espacio_grafo_con_heuristica(
        {"A": {"B": -1}, "B": {"C": -2.5}, "C": {}}, "C", {"A": 2, "B": 1, "C": 0}
    )
    with con_limite(5):
        res = greedy(esp, "A", "C")
    assert res.encontrada is True
    assert res.ruta == ["A", "B", "C"]
    assert res.costo == -3.5 == costo_de_ruta(esp, res.ruta)


def test_un_ciclo_negativo_no_cuelga_a_greedy():
    ciclo = {"A": {"B": -1, "C": 4}, "B": {"A": -1}, "C": {}, "Z": {}}
    esp = espacio_grafo_con_heuristica(ciclo, "C", {"A": 3, "B": 1, "C": 0, "Z": 5})
    with con_limite(5):
        res = greedy(esp, "A", "C")
    assert res.ruta == ["A", "C"] and res.costo == 4.0

    # Sin ruta al objetivo (Z no se alcanza) el ciclo A ↔ B tampoco da vueltas.
    esp = espacio_grafo_con_heuristica(ciclo, "Z", {"A": 3, "B": 1, "C": 2, "Z": 0})
    with con_limite(5):
        res = greedy(esp, "A", "Z")
    assert res.encontrada is False
    assert res.orden_expansion == ["A", "B", "C"]
    assert res.notas[-1] == NOTA_SIN_RUTA


def test_con_cualquier_costo_termina_y_expande_cada_nodo_una_vez():
    costos = [-2, -1, 0, 0, 1, 2, 3, 10**6]
    nodos = [f"N{i}" for i in range(8)]
    for semilla in range(100):
        azar = random.Random(semilla)
        adyacencia = {
            origen: {
                destino: azar.choice(costos)
                for destino in nodos
                if destino != origen and azar.random() < 0.5
            }
            for origen in nodos
        }
        valores = {nodo: azar.randint(0, 9) for nodo in nodos}
        esp = espacio_grafo_con_heuristica(adyacencia, nodos[-1], valores)
        with con_limite(5):
            res = greedy(esp, nodos[0], nodos[-1])
        donde = f"semilla {semilla}"
        assert len(res.orden_expansion) == len(set(res.orden_expansion)) <= len(nodos), donde
        if res.encontrada:
            assert res.costo == costo_de_ruta(esp, res.ruta), donde
        else:
            assert res.ruta is None and res.costo is None, donde


# --- registro de algoritmos ---


def test_registro_de_greedy():
    assert "Greedy" in ALGORITMOS
    assert ALGORITMOS["Greedy"] == Algoritmo("Greedy", greedy, True, True)
    assert ALGORITMOS["Greedy"].requiere_heuristica is True
    # Con una arista negativa la interfaz lo excluye (diseño §5.4 y regla R06).
    assert ALGORITMOS["Greedy"].requiere_costos_no_negativos is True
    assert list(ALGORITMOS)[:4] == ["BFS", "DFS", "UCS", "Greedy"]  # A* viene después


def test_el_registro_ejecuta_el_algoritmo():
    algoritmo = ALGORITMOS["Greedy"]
    res = algoritmo.funcion(espacio_de_ejemplo("grafo_extendido.json"), "A", "H", registrar=False)
    assert res.algoritmo == algoritmo.nombre
    assert res.ruta == ["A", "C", "F", "H"]


def test_un_grafo_sin_heuristica_con_extremos_validos_no_se_puede_correr_desde_el_registro():
    with pytest.raises(ValueError, match="heurística"):
        ALGORITMOS["Greedy"].funcion(espacio_grafo({"A": ["B"], "B": []}), "A", "B")


def test_padre_de_la_entrada_extraida():
    # D entra dos veces a la frontera (por B y por C): la que se expande lleva su propio padre.
    esp = espacio_grafo_con_heuristica(
        ADYACENCIA_CON_REPETIDA, "E", {"A": 3, "B": 2, "C": 2, "D": 1, "E": 0, "Z": 9}
    )
    res = greedy(esp, "A", "E")
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Nodo expandido"].tolist() == ["A", "B", "D", "E"]
    assert tabla["Padre"].tolist() == ["—", "A", "B", "D"]
    assert res.ruta == ["A", "B", "D", "E"]
