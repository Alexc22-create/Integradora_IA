"""Pruebas de A* (con reapertura de nodos) y de su registro.

Los casos límite que comparten todos los algoritmos (laberintos mínimos, extremos inválidos en
un laberinto, el tope de pasos, el laberinto libre de 100 x 100 en tiempo y memoria) están en
``test_casos_limite_busqueda.py``: ahí A* corre sobre laberintos, que siempre tienen distancia
Manhattan. Los grafos de este archivo declaran su heurística con ``espacio_grafo_con_heuristica``.
"""
import dataclasses
import math
import random

import networkx as nx
import pyarrow as pa
import pytest

from integradora.busqueda import ALGORITMOS, Algoritmo, astar
from integradora.busqueda.astar import a_estrella
from integradora.busqueda.resultado import (
    COLUMNAS_POR_ALGORITMO,
    MAX_PASOS_REGISTRADOS,
    NOTA_SIN_RUTA,
    PREFIJO_ENTRADA_IGNORADA,
    PREFIJO_TOPE_DE_PASOS,
    Paso,
    costo_de_ruta,
    formatear_numero,
    pasos_a_dataframe,
)
from integradora.busqueda.ucs import ucs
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

COLUMNAS_ASTAR = [
    "Paso",
    "Frontera antes",
    "Nodo expandido",
    "Padre",
    "g",
    "h",
    "f",
    "Vecinos",
    "Agregados",
    "Frontera después",
    "Visitados",
    "Actualización de padres",
]
NOTA_NEGATIVO = "A* requiere costos no negativos: la arista {origen} → {destino} cuesta {costo}"

# La interfaz excluye A* con costos negativos, pero una llamada directa debe terminar. Un ciclo
# negativo más la reapertura mejoraría A y B sin fin.
CICLO_NEGATIVO = {"A": {"B": -1, "C": 4}, "B": {"A": -1}, "C": {}}
H_DEL_CICLO = {"A": 3, "B": 1, "C": 0}

# Una h admisible pero NO consistente: h(B) = 7 baja de golpe a h(A) = 0 por una arista de costo 1.
#   S → A (4), S → B (1), B → A (1), A → G (6): el mejor camino es S, B, A, G (costo 8).
# A sale primero (f = 4) con g = 4; B (f = 8) llega después y mejora A a g = 2: A se reabre.
GRAFO_DE_REAPERTURA = {"S": {"A": 4, "B": 1}, "A": {"G": 6}, "B": {"A": 1}, "G": {}}
H_DE_REAPERTURA = {"S": 5, "A": 0, "B": 7, "G": 0}

# Como el anterior, con A → G de 20 y un nodo X al que se llega dos veces (g = 6 desde S y g = 2
# desde B) antes de expandirlo: la entrada con g = 6 queda obsoleta y se ignora. Q (f = ∞ si no
# declara h) y Z (aislado) sirven para las notas.
GRAFO_CON_OBSOLETA = {
    "S": {"A": 4, "B": 1, "X": 6, "Q": 50},
    "A": {"G": 20},
    "B": {"A": 1, "X": 1},
    "X": {},
    "Q": {},
    "G": {},
    "Z": {},
}
H_CON_OBSOLETA = {"S": 5, "A": 0, "B": 7, "X": 3}


def _reapertura(valores=H_DE_REAPERTURA):
    return espacio_grafo_con_heuristica(GRAFO_DE_REAPERTURA, "G", valores)


def _ignoradas(res) -> list[str]:
    return [nota for nota in res.notas if nota.startswith(PREFIJO_ENTRADA_IGNORADA)]


# --- grafo de clase (grafo_extendido.json, A → H) ---


def test_golden():
    esp = espacio_de_ejemplo("grafo_extendido.json")
    res = a_estrella(esp, "A", "H")
    assert res.algoritmo == "A*"
    assert res.encontrada is True
    assert res.ruta == ["A", "C", "F", "H"]
    assert res.costo == 9.0
    assert res.orden_expansion == ["A", "C", "F", "H"]
    assert res.expansiones == 4
    # A (el inicio); B y C; E y F; H. A no vuelve a la cola: su g sería 10 > 0.
    assert res.generados == 6
    assert res.tiempo_s is None
    assert res.notas == []
    # Frente a las 8 expansiones de UCS en el mismo grafo.
    assert ucs(esp, "A", "H").expansiones == 8


def test_exige_heuristica():
    # grafo_costos.json no declara ninguna h; grafo_extendido.json la declara hacia H, no hacia G.
    with pytest.raises(ValueError, match="heurística"):
        a_estrella(espacio_de_ejemplo("grafo_costos.json"), "A", "H")
    with pytest.raises(ValueError, match="heurística") as error:
        a_estrella(espacio_de_ejemplo("grafo_extendido.json"), "A", "G")
    assert "G" in str(error.value)  # el mensaje nombra el objetivo
    # También con registrar=False o con inicio igual a objetivo: no depende de armar la tabla.
    with pytest.raises(ValueError, match="heurística"):
        a_estrella(espacio_de_ejemplo("grafo_costos.json"), "A", "H", registrar=False)
    with pytest.raises(ValueError, match="heurística"):
        a_estrella(espacio_de_ejemplo("grafo_costos.json"), "C", "C")


def test_extremo_invalido_da_un_resultado_limpio_antes_de_exigir_la_heuristica():
    # grafo_costos.json no tiene h: con extremos válidos lanzaría, con uno inválido no.
    esp = espacio_de_ejemplo("grafo_costos.json")
    for inicio, objetivo, malos in [
        ("Z", "H", [("inicio", "Z")]),
        ("A", "Z", [("objetivo", "Z")]),
        ("Y", "Z", [("inicio", "Y"), ("objetivo", "Z")]),
    ]:
        res = a_estrella(esp, inicio, objetivo)
        assert res.algoritmo == "A*"
        assert res.encontrada is False
        assert res.ruta is None and res.costo is None
        assert res.orden_expansion == [] and res.pasos == []
        assert res.expansiones == 0 and res.generados == 0
        assert len(res.notas) == len(malos)
        for nota, (rol, texto) in zip(res.notas, malos):
            assert nota.startswith(f"El {rol} {texto} no es un estado del problema")


def test_laberinto_clase():
    esp = espacio_de_ejemplo("laberinto_clase.json")
    res = a_estrella(esp, (0, 0), (9, 11))
    assert res.encontrada is True
    assert res.costo == 26.0
    assert res.ruta[0] == (0, 0) and res.ruta[-1] == (9, 11)
    assert len(res.ruta) - 1 == 26 and res.costo == costo_de_ruta(esp, res.ruta)
    assert res.expansiones <= ucs(esp, (0, 0), (9, 11)).expansiones
    assert res.notas == []  # con costo uniforme y Manhattan nunca aparece un g menor


# --- reapertura: una h admisible pero no consistente ---


def test_un_nodo_expandido_se_reabre_cuando_aparece_un_g_menor():
    res = a_estrella(_reapertura(), "S", "G")
    assert res.encontrada is True
    # A sale con g = 4 (f = 4), B mejora A a g = 2 y A se expande otra vez.
    assert res.orden_expansion == ["S", "A", "B", "A", "G"]
    assert res.expansiones == 5
    assert res.ruta == ["S", "B", "A", "G"]
    assert res.costo == 8.0  # sin reabrir A, la ruta sería S, A, G con costo 10
    # S; A y B; G (desde A); A otra vez (reapertura); G (con g = 8).
    assert res.generados == 6
    assert res.notas == ["Se reabrió 1 nodo: A"]
    assert res.costo == ucs(_reapertura(), "S", "G").costo


def test_los_pasos_de_una_reapertura_a_mano():
    res = a_estrella(_reapertura(), "S", "G")
    esperado = [
        # actual, antes, vecinos, agregados, después, visitados, (g, h, f), padre, actualización
        ("S", [(5, "S")], ["A", "B"], ["A", "B"], [(4, "A"), (8, "B")], ["S"], (0, 5, 5),
         None, "A: padre S, B: padre S"),
        ("A", [(4, "A"), (8, "B")], ["G"], ["G"], [(8, "B"), (10, "G")], ["S", "A"], (4, 0, 4),
         "S", "G: padre A"),
        # B mejora a A: A cambia de padre (S → B).
        ("B", [(8, "B"), (10, "G")], ["A"], ["A"], [(2, "A"), (10, "G")], ["S", "A", "B"],
         (1, 7, 8), "S", "A: padre S → B"),
        # A otra vez: la reapertura tiene su propio paso, y "visitados" no repite a A. Ahora su
        # padre es B, y G mejora su g con el mismo padre (A): no se anota un cambio de padre.
        ("A", [(2, "A"), (10, "G")], ["G"], ["G"], [(8, "G"), (10, "G")], ["S", "A", "B"],
         (2, 0, 2), "B", "G: padre A"),
        ("G", [(8, "G"), (10, "G")], [], [], [(10, "G")], ["S", "A", "B", "G"], (8, 0, 8),
         "A", ""),
    ]
    assert len(res.pasos) == len(esperado)
    for i, (paso, fila) in enumerate(zip(res.pasos, esperado)):
        actual, antes, vecinos, agregados, despues, visitados, (g, h, f), padre, cambios = fila
        assert paso.iteracion == i and paso.actual == actual
        assert paso.frontera_antes == [(float(a), n) for a, n in antes]
        assert paso.vecinos == vecinos and paso.agregados == agregados
        assert paso.frontera_despues == [(float(a), n) for a, n in despues]
        assert paso.visitados == visitados
        assert paso.extra == {
            "g": float(g),
            "h": float(h),
            "f": float(f),
            "padre": padre,
            "Actualización de padres": cambios,
        }


def test_la_tabla_de_una_reapertura_repite_el_nodo_y_visitados_no():
    esp = _reapertura()
    tabla, _ = pasos_a_dataframe(a_estrella(esp, "S", "G"), esp)
    assert tabla["Nodo expandido"].tolist() == ["S", "A", "B", "A", "G"]
    assert tabla["Paso"].tolist() == [0, 1, 2, 3, 4]
    assert tabla["g"].tolist() == [0.0, 4.0, 1.0, 2.0, 8.0]
    assert tabla["Visitados"].tolist() == [
        "[S]", "[S, A]", "[S, A, B]", "[S, A, B]", "[S, A, B, G]",
    ]
    pa.Table.from_pandas(tabla)


def test_un_nodo_reabierto_dos_veces_cuenta_sus_reaperturas_en_la_nota():
    # A sale con g = 10, luego con 6 (por P1) y luego con 3 (por P2): tres expansiones.
    esp = espacio_grafo_con_heuristica(
        {"S": {"A": 10, "P1": 1, "P2": 1}, "P1": {"A": 5}, "P2": {"A": 2}, "A": {"G": 20}, "G": {}},
        "G",
        {"S": 0, "A": 0, "P1": 11, "P2": 13, "G": 0},
    )
    res = a_estrella(esp, "S", "G")
    assert res.orden_expansion == ["S", "A", "P1", "A", "P2", "A", "G"]
    assert [paso.extra["g"] for paso in res.pasos if paso.actual == "A"] == [10.0, 6.0, 3.0]
    assert res.ruta == ["S", "P2", "A", "G"] and res.costo == 23.0
    assert res.generados == 9
    assert res.notas == ["Se reabrió 1 nodo: A (2 reaperturas en total)"]
    assert res.pasos[-1].visitados == ["S", "A", "P1", "P2", "G"]


def _grafo_de_reaperturas(cuantos: int):
    """S llega a N1..Nk con g = 10 (f = 10) y a P con g = 1 (f = 11); P los mejora a g = 2.

    Los k nodos se expanden dos veces, y a G (desde N1) se llega con g = 22.
    """
    nodos = [f"N{i}" for i in range(1, cuantos + 1)]
    adyacencia = {"S": {**{n: 10 for n in nodos}, "P": 1}, "P": {n: 1 for n in nodos}, "G": {}}
    adyacencia.update({n: {"G": 20} for n in nodos})
    valores = {"S": 0, "P": 10, "G": 0, **{n: 0 for n in nodos}}
    return espacio_grafo_con_heuristica(adyacencia, "G", valores)


@pytest.mark.parametrize(
    "cuantos, nota",
    [
        (1, "Se reabrió 1 nodo: N1"),
        (2, "Se reabrieron 2 nodos: N1, N2"),
        (5, "Se reabrieron 5 nodos: N1, N2, N3, N4, N5"),
        (6, "Se reabrieron 6 nodos: N1, N2, N3, N4, N5 y 1 más"),
        (8, "Se reabrieron 8 nodos: N1, N2, N3, N4, N5 y 3 más"),
    ],
)
def test_la_nota_de_nodos_reabiertos_es_una_sola_y_acotada(cuantos, nota):
    res = a_estrella(_grafo_de_reaperturas(cuantos), "S", "G")
    assert res.encontrada is True and res.costo == 22.0
    assert res.expansiones == 2 * cuantos + 3 and res.generados == 2 * cuantos + 4
    assert res.notas == [nota]


# --- entradas obsoletas ---


def test_un_nodo_mejorado_antes_de_expandirse_deja_una_entrada_ignorada():
    # Con h = 0 en todo, A* se comporta como UCS: A entra con g = 4 y, antes de que salga,
    # B lo mejora a g = 2. La entrada con g = 4 se ignora al extraerla (no es una reapertura).
    esp = _reapertura(dict.fromkeys("SABG", 0))
    res = a_estrella(esp, "S", "G")
    assert res.orden_expansion == ["S", "B", "A", "G"]
    assert res.generados == 5  # S; A y B; A (g = 2); G
    assert res.ruta == ["S", "B", "A", "G"] and res.costo == 8.0
    assert res.notas == ["Entrada ignorada: A con f 4 (g 4)"]


def test_las_entradas_ignoradas_no_son_filas_ni_consumen_iteracion():
    esp = espacio_grafo_con_heuristica(GRAFO_CON_OBSOLETA, "G", H_CON_OBSOLETA)
    res = a_estrella(esp, "S", "G")
    assert res.orden_expansion == ["S", "A", "B", "A", "X", "G"]
    assert res.generados == 9
    assert res.ruta == ["S", "B", "A", "G"] and res.costo == 22.0
    # X sale con g = 2 (f = 5); la entrada con g = 6 (f = 9) se ignora antes de extraer G.
    assert _ignoradas(res) == ["Entrada ignorada: X con f 9 (g 6)"]
    assert [paso.iteracion for paso in res.pasos] == [0, 1, 2, 3, 4, 5]
    assert [paso.actual for paso in res.pasos] == res.orden_expansion
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Paso"].tolist() == [0, 1, 2, 3, 4, 5] and len(tabla) == res.expansiones
    # La cola de antes de extraer G ya no lleva la entrada obsoleta que se acaba de ignorar
    # (Q, sin h, espera al final con f = ∞).
    assert res.pasos[-2].frontera_despues == [(9.0, "X"), (22.0, "G"), (24.0, "G"), (math.inf, "Q")]
    assert res.pasos[-1].frontera_antes == [(22.0, "G"), (24.0, "G"), (math.inf, "Q")]


def test_con_h_infinita_las_entradas_de_un_nodo_se_ordenan_por_g():
    # N (sin h) entra con g = 5 y luego con g = 2: las dos valen f = ∞ y empatan por nombre,
    # así que sale primero la de menor g y la otra se ignora. Z (aislado) no se alcanza.
    esp = espacio_grafo_con_heuristica(
        {"S": {"N": 5, "M": 1}, "M": {"N": 1}, "N": {}, "Z": {}}, "Z", {"S": 0, "Z": 0}
    )
    res = a_estrella(esp, "S", "Z")
    assert res.orden_expansion == ["S", "M", "N"]
    assert [paso.extra["g"] for paso in res.pasos] == [0.0, 1.0, 2.0]
    assert res.notas == [
        PREFIJO_SIN_H + "N, M",
        "Entrada ignorada: N con f ∞ (g 5)",
        NOTA_SIN_RUTA,
    ]


# --- h ausente: infinita, salvo en el objetivo ---


def _grafo_parcial(sin_h: int):
    """A → N1..Nk y N1 → Z; solo A y Z declaran h. El objetivo es Z."""
    ninguno = [f"N{i}" for i in range(1, sin_h + 1)]
    return espacio_grafo_con_heuristica(
        {"A": ninguno, "N1": ["Z"], "Z": [], **{n: [] for n in ninguno[1:]}},
        "Z",
        {"A": 8, "Z": 0},
    )


def test_un_nodo_sin_h_vale_infinito_y_se_ve_en_la_tabla():
    esp = _grafo_parcial(2)
    res = a_estrella(esp, "A", "Z")
    assert res.encontrada is True and res.ruta == ["A", "N1", "Z"] and res.costo == 2.0
    # N1 y N2 valen f = ∞ y se desempatan por nombre; Z (g = 2, f = 2) sale en cuanto entra.
    assert res.orden_expansion == ["A", "N1", "Z"]
    assert res.notas == [PREFIJO_SIN_H + "N1, N2"]
    assert res.pasos[1].extra == {
        "g": 1.0, "h": math.inf, "f": math.inf, "padre": "A", "Actualización de padres": "Z: padre N1",
    }

    tabla, _ = pasos_a_dataframe(res, esp)
    assert list(tabla.columns) == COLUMNAS_ASTAR
    # Una columna con un ∞ pasa entera a texto; g sigue siendo numérica.
    assert tabla["h"].tolist() == ["8", "∞", "0"]
    assert tabla["f"].tolist() == ["8", "∞", "2"]
    assert tabla["g"].tolist() == [0.0, 1.0, 2.0]
    assert tabla.iloc[0]["Frontera después"] == "[(∞, N1), (∞, N2)]"
    assert tabla.iloc[1]["Frontera después"] == "[(2, Z), (∞, N2)]"
    pa.Table.from_pandas(tabla)


def test_la_nota_de_h_ausente_es_una_sola_y_acotada():
    res = a_estrella(_grafo_parcial(7), "A", "Z")
    assert res.encontrada is True
    assert res.notas == [PREFIJO_SIN_H + "N1, N2, N3, N4, N5 y 2 más"]


def test_si_ningun_nodo_expandido_vale_infinito_g_h_y_f_siguen_siendo_numericas():
    # El nodo sin h entra a la frontera pero nunca se expande: ninguna columna tiene ∞.
    esp = espacio_grafo_con_heuristica({"A": ["B", "Z"], "B": [], "Z": []}, "Z", {"A": 3, "Z": 0})
    res = a_estrella(esp, "A", "Z")
    assert res.notas == [PREFIJO_SIN_H + "B"]
    tabla, _ = pasos_a_dataframe(res, esp)
    for columna in ("g", "h", "f"):
        assert tabla[columna].dtype == float, columna
    assert tabla["f"].tolist() == [3.0, 1.0]


def test_el_objetivo_sin_h_vale_cero_y_se_encuentra_por_su_f_no_al_final():
    # Z no declara h: vale 0 (con ∞ saldría el último, detrás de B y C). Sale por su f = 1.
    esp = espacio_grafo_con_heuristica(
        {"A": ["B", "Z"], "B": ["C"], "C": [], "Z": []}, "Z", {"A": 3, "B": 1, "C": 2}
    )
    res = a_estrella(esp, "A", "Z")
    assert res.ruta == ["A", "Z"] and res.costo == 1.0
    assert res.orden_expansion == ["A", "Z"]
    assert res.notas == [nota_objetivo_sin_h("Z")]
    assert res.pasos[-1].extra == {
        "g": 1.0, "h": 0.0, "f": 1.0, "padre": "A", "Actualización de padres": "",
    }


# --- orden final de las notas ---


def test_orden_de_las_notas_con_el_objetivo_sin_h_reapertura_tope_e_ignoradas(monkeypatch):
    # G (el objetivo) y Q no declaran h: G vale 0 y Q vale ∞ (queda en la cola sin expandirse).
    esp = espacio_grafo_con_heuristica(GRAFO_CON_OBSOLETA, "G", H_CON_OBSOLETA)
    completo = a_estrella(esp, "S", "G")
    assert completo.notas == [
        nota_objetivo_sin_h("G"),
        PREFIJO_SIN_H + "Q",
        "Se reabrió 1 nodo: A",
        "Entrada ignorada: X con f 9 (g 6)",
    ]
    con_tope(monkeypatch, 2)
    res = a_estrella(esp, "S", "G")
    assert res.notas == [
        nota_objetivo_sin_h("G"),
        PREFIJO_SIN_H + "Q",
        "Se reabrió 1 nodo: A",
        nota_del_tope(2, 6),
        "Entrada ignorada: X con f 9 (g 6)",
    ]
    assert res.notas[3].startswith(PREFIJO_TOPE_DE_PASOS)


def test_orden_de_las_notas_sin_ruta_termina_con_la_de_ruta_inexistente(monkeypatch):
    # Z es el objetivo y no se alcanza: A* agota la cola, expande G y Q y no hay nota del objetivo.
    esp = espacio_grafo_con_heuristica(GRAFO_CON_OBSOLETA, "Z", {**H_CON_OBSOLETA, "G": 0, "Z": 0})
    con_tope(monkeypatch, 2)
    res = a_estrella(esp, "S", "Z")
    assert res.encontrada is False and res.ruta is None and res.costo is None
    assert res.orden_expansion == ["S", "A", "B", "A", "X", "G", "Q"]
    assert res.notas == [
        PREFIJO_SIN_H + "Q",
        "Se reabrió 1 nodo: A",
        nota_del_tope(2, 7),
        "Entrada ignorada: X con f 9 (g 6)",
        "Entrada ignorada: G con f 24 (g 24)",
        NOTA_SIN_RUTA,
    ]


# --- sin ruta, inicio igual a objetivo ---


def test_objetivo_inalcanzable():
    esp = espacio_grafo_con_heuristica(
        {"A": ["B"], "B": ["A"], "Z": []}, "Z", {"A": 2, "B": 1, "Z": 0}
    )
    res = a_estrella(esp, "A", "Z")
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.orden_expansion == ["A", "B"] and "Z" not in res.orden_expansion
    assert res.notas == [NOTA_SIN_RUTA]
    assert res.generados == 2  # A y B; A no vuelve a la cola desde B (g = 2 > 0)
    assert res.pasos[-1].frontera_despues == []


def test_inicio_igual_objetivo():
    res = a_estrella(espacio_de_ejemplo("grafo_extendido.json"), "H", "H")
    assert res.encontrada is True
    assert res.ruta == ["H"] and res.costo == 0.0
    assert res.orden_expansion == ["H"]
    assert res.expansiones == 1 and res.generados == 1
    (paso,) = res.pasos
    assert paso.frontera_antes == [(0.0, "H")]
    assert paso.vecinos == [] and paso.agregados == [] and paso.frontera_despues == []
    assert paso.extra == {
        "g": 0.0, "h": 0.0, "f": 0.0, "padre": None, "Actualización de padres": "",
    }
    assert res.notas == []


# --- tabla ---


def test_columnas_de_a_estrella():
    assert COLUMNAS_POR_ALGORITMO["A*"] == COLUMNAS_ASTAR
    # Las de BFS con g, h y f tras el nodo actual.
    assert COLUMNAS_POR_ALGORITMO["BFS"] == [
        "Nodo extraído" if c == "Nodo expandido" else c
        for c in COLUMNAS_ASTAR
        if c not in ("g", "h", "f", "Actualización de padres")
    ]
    assert COLUMNAS_POR_ALGORITMO["A*"] is not COLUMNAS_POR_ALGORITMO["Greedy"]


def test_tabla():
    esp = espacio_de_ejemplo("grafo_extendido.json")
    tabla, truncada = pasos_a_dataframe(a_estrella(esp, "A", "H"), esp)
    assert truncada is False
    assert list(tabla.columns) == COLUMNAS_ASTAR
    assert len(tabla) == 4
    # Ninguna columna sale vacía: una errata en la clave de ``extra`` dejaría g, h o f así.
    for columna in COLUMNAS_ASTAR:
        assert tabla[columna].notna().any(), columna
    assert tabla["g"].tolist() == [0.0, 5.0, 7.0, 9.0]
    assert tabla["h"].tolist() == [8.0, 4.0, 2.0, 0.0]
    assert tabla["f"].tolist() == [8.0, 9.0, 9.0, 9.0]
    for columna in ("g", "h", "f"):
        assert tabla[columna].dtype == float, columna
    assert tabla["Paso"].dtype == int
    assert tabla["Nodo expandido"].tolist() == ["A", "C", "F", "H"]

    assert tabla.iloc[0].to_dict() == {
        "Paso": 0,
        "Frontera antes": "[(8, A)]",
        "Nodo expandido": "A",
        "Padre": "—",
        "Actualización de padres": "B: padre A, C: padre A",
        "g": 0.0,
        "h": 8.0,
        "f": 8.0,
        "Vecinos": "[B, C]",
        "Agregados": "[B, C]",
        "Frontera después": "[(9, C), (12, B)]",
        "Visitados": "[A]",
    }
    assert tabla.iloc[1].to_dict() == {
        "Paso": 1,
        "Frontera antes": "[(9, C), (12, B)]",
        "Nodo expandido": "C",
        "Padre": "A",
        "Actualización de padres": "E: padre C, F: padre C",
        "g": 5.0,
        "h": 4.0,
        "f": 9.0,
        "Vecinos": "[A, E, F]",
        "Agregados": "[E, F]",  # A no: su g sería 10 > 0
        "Frontera después": "[(9, F), (10, E), (12, B)]",
        "Visitados": "[A, C]",
    }
    # La fila del objetivo no expande: sin vecinos, pero con la frontera de antes.
    assert tabla.iloc[3].to_dict() == {
        "Paso": 3,
        "Frontera antes": "[(9, H), (10, E), (12, B)]",
        "Nodo expandido": "H",
        "Padre": "F",
        "Actualización de padres": "",
        "g": 9.0,
        "h": 0.0,
        "f": 9.0,
        "Vecinos": "[]",
        "Agregados": "[]",
        "Frontera después": "[(10, E), (12, B)]",
        "Visitados": "[A, C, F, H]",
    }
    pa.Table.from_pandas(tabla)


def test_tabla_en_laberinto():
    esp = espacio_de_ejemplo("laberinto_notas.json")
    res = a_estrella(esp, (0, 0), (3, 3))
    assert res.ruta == [(0, 0), (0, 1), (1, 1), (2, 1), (2, 2), (2, 3), (3, 3)]
    assert res.costo == 6.0
    tabla, _ = pasos_a_dataframe(res, esp)
    for columna in COLUMNAS_ASTAR:
        assert tabla[columna].notna().any(), columna
    assert tabla.iloc[0].to_dict() == {
        "Paso": 0,
        "Frontera antes": "[(6, (0, 0))]",
        "Nodo expandido": "(0, 0)",
        "Padre": "—",
        "Actualización de padres": "(0, 1): padre (0, 0)",
        "g": 0.0,
        "h": 6.0,
        "f": 6.0,
        "Vecinos": "[(0, 1)]",
        "Agregados": "[(0, 1)]",
        "Frontera después": "[(6, (0, 1))]",
        "Visitados": "[(0, 0)]",
    }
    assert tabla["f"].tolist() == [6.0] * len(tabla)  # Manhattan es exacta en este camino
    pa.Table.from_pandas(tabla)


def test_pasos_en_crudo_son_floats_y_no_comparten_listas():
    res = a_estrella(espacio_de_ejemplo("grafo_extendido.json"), "A", "H")
    primero, segundo = res.pasos[:2]
    assert primero.frontera_antes == [(8.0, "A")]
    assert primero.vecinos == ["B", "C"]  # estados sueltos, en el orden del grafo
    assert primero.frontera_despues == [(9.0, "C"), (12.0, "B")]  # (f, nodo)
    assert primero.visitados == ["A"]
    assert segundo.frontera_antes == primero.frontera_despues
    assert res.pasos[-1].visitados == res.orden_expansion
    for paso in res.pasos:
        assert all(isinstance(paso.extra[clave], float) for clave in ("g", "h", "f"))
        assert isinstance(paso.extra["Actualización de padres"], str)
        assert all(isinstance(f, float) for f, _nodo in paso.frontera_antes + paso.frontera_despues)
    for anterior, siguiente in zip(res.pasos, res.pasos[1:]):
        assert anterior.frontera_despues is not siguiente.frontera_antes
        assert anterior.visitados is not siguiente.visitados
    assert res.pasos[0].frontera_antes == [(8.0, "A")]  # no creció después
    assert res.pasos[0].visitados == ["A"]


# --- desempate y nombres difíciles ---


def test_desempate_por_nombre_del_nodo_cuando_f_y_h_empatan():
    # C está antes que B en el grafo, pero con la misma f (2) y la misma h (1) sale primero B.
    esp = espacio_grafo_con_heuristica(
        {"A": ["C", "B"], "B": ["D"], "C": ["D"], "D": []}, "D", {"A": 2, "B": 1, "C": 1, "D": 0}
    )
    res = a_estrella(esp, "A", "D")
    # D (f = 2, h = 0) sale antes que C (f = 2, h = 1) y se encuentra sin expandir C.
    assert res.orden_expansion == ["A", "B", "D"]
    assert res.ruta == ["A", "B", "D"]
    assert res.generados == 4  # A, C, B y D


def test_a_igual_f_sale_primero_el_de_menor_h_y_la_frontera_de_la_tabla_va_en_ese_orden():
    # S → A (1) → G (3) y S → B (3) → G (1) cuestan 4 los dos. A y B valen f = 4, pero B está más
    # cerca de la meta (h = 1 contra 3): sale antes aunque "A" va antes por nombre.
    esp = espacio_grafo_con_heuristica(
        {"S": {"A": 1, "B": 3}, "A": {"G": 3}, "B": {"G": 1}, "G": {}},
        "G",
        {"S": 4, "A": 3, "B": 1, "G": 0},
    )
    res = a_estrella(esp, "S", "G")
    assert res.orden_expansion == ["S", "B", "G"]  # con (f, nodo) habría expandido A y B
    assert res.ruta == ["S", "B", "G"] and res.costo == 4.0
    assert res.generados == 4  # S, A, B y G
    assert [paso.extra["h"] for paso in res.pasos] == [4.0, 1.0, 0.0]
    # La frontera de la tabla va en el orden en que sale de la cola (f, h, nodo) y muestra
    # (f, nodo): a igual f no está ordenada por nombre, y la primera es la que se extrae.
    assert [paso.frontera_despues for paso in res.pasos] == [
        [(4.0, "B"), (4.0, "A")],
        [(4.0, "G"), (4.0, "A")],
        [(4.0, "A")],
    ]
    assert [paso.frontera_antes[0][1] for paso in res.pasos] == res.orden_expansion
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Frontera después"].tolist() == [
        "[(4, B), (4, A)]", "[(4, G), (4, A)]", "[(4, A)]",
    ]


def test_desempate_en_laberinto_por_fila_y_columna():
    # A igual f = 2 la cola ordena las celdas por (fila, columna): (0, 1) antes que (1, 0).
    res = a_estrella(espacio_laberinto([[0, 0, 0]] * 3), (1, 1), (0, 0))
    assert res.orden_expansion == [(1, 1), (0, 1), (0, 0)]
    assert res.ruta == [(1, 1), (0, 1), (0, 0)] and res.costo == 2.0


def test_nombres_que_parecen_numeros_o_markdown_desempatan_por_texto_y_se_serializan():
    nombres = ["10", "9", "a b", "[x]", "**n**", "∞"]
    esp = espacio_grafo_con_heuristica(
        {"S": {n: 1 for n in nombres}, **{n: {"G": 2} for n in nombres}, "G": {}},
        "G",
        {"S": 2, "G": 0, **{n: 1 for n in nombres}},
    )
    res = a_estrella(esp, "S", "G")
    # Todos valen f = 2 y G, f = 3: salen por orden de texto ("10" antes que "9"), no numérico.
    assert res.orden_expansion == ["S", "**n**", "10", "9", "[x]", "a b", "∞", "G"]
    assert res.ruta[0] == "S" and res.ruta[-1] == "G" and res.costo == 3.0
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Nodo expandido"].tolist() == res.orden_expansion
    assert tabla.iloc[0]["Frontera después"] == (
        "[(2, **n**), (2, 10), (2, 9), (2, [x]), (2, a b), (2, ∞)]"
    )
    assert tabla.iloc[0]["Agregados"] == "[10, 9, a b, [x], **n**, ∞]"
    pa.Table.from_pandas(tabla)


# --- propiedades en grafos aleatorios ---


def _grafo_conexo_aleatorio(semilla: int):
    """Grafo de 8 nodos conexo (aristas de ida y vuelta, costos enteros de 1 a 9 por sentido).

    Devuelve ``(adyacencia, grafo de networkx, meta, inicio)``.
    """
    azar = random.Random(semilla)
    nodos = [f"N{i}" for i in range(8)]
    adyacencia: dict[str, dict[str, int]] = {n: {} for n in nodos}
    pares = [(nodos[i], nodos[azar.randrange(i)]) for i in range(1, 8)]  # un árbol que une todo
    pares += [(a, b) for i, a in enumerate(nodos) for b in nodos[:i] if azar.random() < 0.25]
    for a, b in pares:
        adyacencia[a][b] = azar.randint(1, 9)
        adyacencia[b][a] = azar.randint(1, 9)
    grafo = nx.DiGraph()
    grafo.add_nodes_from(adyacencia)
    for origen, destinos in adyacencia.items():
        for destino, costo in destinos.items():
            grafo.add_edge(origen, destino, weight=costo)
    return adyacencia, grafo, azar.choice(nodos), azar.choice(nodos)


def test_igual_a_ucs_con_heuristica_admisible_no_consistente():
    reaperturas = 0
    for semilla in range(200):
        adyacencia, grafo, meta, inicio = _grafo_conexo_aleatorio(semilla)
        azar = random.Random(f"h-{semilla}")
        # h(n) = distancia real a la meta * un número de 0 a 1: admisible, casi nunca consistente.
        distancia = nx.single_source_dijkstra_path_length(grafo.reverse(), meta, weight="weight")
        valores = {n: distancia[n] * azar.uniform(0, 1) for n in adyacencia}
        valores[meta] = 0.0
        esp = espacio_grafo_con_heuristica(adyacencia, meta, valores)
        res = a_estrella(esp, inicio, meta)
        donde = f"semilla {semilla}, de {inicio} a {meta}"
        assert res.encontrada is True, donde
        assert res.costo == ucs(esp, inicio, meta).costo, donde
        reaperturas += len(res.orden_expansion) - len(set(res.orden_expansion))
    # La propiedad no es vacía: en estos grafos A* sí reabre nodos.
    assert reaperturas > 0


def _laberinto_aleatorio(semilla: int):
    azar = random.Random(semilla)
    matriz = [[1 if azar.random() < 0.3 else 0 for _ in range(8)] for _ in range(8)]
    libres = [(f, c) for f in range(8) for c in range(8) if matriz[f][c] == 0]
    return matriz, azar.choice(libres), azar.choice(libres)


def test_en_laberintos_con_paredes_el_costo_es_el_de_ucs_y_nunca_se_reabre():
    con_ruta = con_obsoletas = 0
    for semilla in range(100):
        matriz, inicio, objetivo = _laberinto_aleatorio(semilla)
        esp = espacio_laberinto(matriz)
        res, esperado = a_estrella(esp, inicio, objetivo), ucs(esp, inicio, objetivo)
        donde = f"semilla {semilla}, de {inicio} a {objetivo}"
        assert res.encontrada == esperado.encontrada, donde
        assert res.costo == esperado.costo, donde
        # Manhattan es consistente: cada celda se expande una sola vez y no hay nota de reapertura.
        assert len(res.orden_expansion) == len(set(res.orden_expansion)), donde
        assert res.notas == _ignoradas(res) + ([] if res.encontrada else [NOTA_SIN_RUTA]), donde
        if res.encontrada:
            con_ruta += 1
            assert res.costo == costo_de_ruta(esp, res.ruta), donde
        con_obsoletas += bool(_ignoradas(res))
    assert con_ruta > 30 and con_obsoletas > 0  # hay laberintos con ruta y con entradas obsoletas


def test_con_una_h_no_admisible_la_ruta_es_valida_pero_puede_no_ser_la_optima():
    # S → G cuesta 10; S → A → G cuesta 2, pero h(A) = 100 sobreestima y A* se va por S → G.
    esp = espacio_grafo_con_heuristica(
        {"S": {"G": 10, "A": 1}, "A": {"G": 1}, "G": {}}, "G", {"S": 0, "A": 100, "G": 0}
    )
    res = a_estrella(esp, "S", "G")
    assert res.ruta == ["S", "G"] and res.costo == 10.0
    assert ucs(esp, "S", "G").costo == 2.0


# --- A* contra una referencia que ordena la frontera de cero en cada paso ---


def _referencia(adyacencia, valores, inicio, objetivo):
    """A* escrito sin trucos: lista abierta, el mínimo de ``(f, h, nodo, g)`` y la cola ordenada de
    cero en cada paso con esa misma clave (sin reutilizar la del paso anterior), mostrada como
    pares ``(f, nodo)``."""

    def h(nodo):
        return valores.get(nodo, 0.0 if nodo == objetivo else math.inf)

    abiertas = [(h(inicio), h(inicio), inicio, 0.0)]  # (f, h, nodo, g)
    mejor_g = {inicio: 0.0}
    padre = {inicio: None}
    generados, visitados, orden, pasos, ignoradas = 1, [], [], [], []
    encontrada = False
    while abiertas:
        entrada = min(abiertas)
        f, h_nodo, nodo, g = entrada
        if g > mejor_g[nodo]:
            abiertas.remove(entrada)
            ignoradas.append(
                f"Entrada ignorada: {nodo} con f {formatear_numero(f)} (g {formatear_numero(g)})"
            )
            continue
        antes = [(f2, n2) for f2, _h2, n2, _g in sorted(abiertas)]
        abiertas.remove(entrada)
        orden.append(nodo)
        if nodo not in visitados:
            visitados.append(nodo)
        vecinos = [] if nodo == objetivo else list(adyacencia[nodo].items())
        agregados = []
        padre_del_nodo = padre[nodo]
        cambios = []
        for vecino, costo in vecinos:
            if vecino not in mejor_g or g + costo < mejor_g[vecino]:
                if vecino in padre and padre[vecino] != nodo:
                    cambios.append(f"{vecino}: padre {padre[vecino]} → {nodo}")
                else:
                    cambios.append(f"{vecino}: padre {nodo}")
                mejor_g[vecino] = g + costo
                padre[vecino] = nodo
                abiertas.append((g + costo + h(vecino), h(vecino), vecino, g + costo))
                agregados.append(vecino)
        generados += len(agregados)
        pasos.append(
            Paso(
                iteracion=len(pasos),
                actual=nodo,
                frontera_antes=antes,
                vecinos=[v for v, _c in vecinos],
                agregados=agregados,
                frontera_despues=[(f2, n2) for f2, _h2, n2, _g in sorted(abiertas)],
                visitados=list(visitados),
                extra={
                    "g": g,
                    "h": h_nodo,
                    "f": f,
                    "padre": padre_del_nodo,
                    "Actualización de padres": ", ".join(cambios),
                },
            )
        )
        if nodo == objetivo:
            encontrada = True
            break
    ruta = None
    if encontrada:
        ruta, nodo = [], objetivo
        while nodo is not None:
            ruta.append(nodo)
            nodo = padre[nodo]
        ruta.reverse()
    return {
        "orden": orden,
        "generados": generados,
        "pasos": pasos,
        "ignoradas": ignoradas,
        "ruta": ruta,
    }


def _grafo_aleatorio_con_h(semilla: int):
    """9 nodos, costos de 0 a 9 (también 0) y h entera de 0 a 14 que falta en el 20 % de los nodos."""
    azar = random.Random(semilla)
    nodos = [f"N{i}" for i in range(9)]
    probabilidad = azar.uniform(0.15, 0.5)
    adyacencia = {
        origen: {
            destino: azar.randint(0, 9)
            for destino in nodos
            if destino != origen and azar.random() < probabilidad
        }
        for origen in nodos
    }
    valores = {n: float(azar.randint(0, 14)) for n in nodos if azar.random() < 0.8}
    return adyacencia, valores, azar.choice(nodos), azar.choice(nodos)


def test_reutilizar_la_cola_ordenada_da_lo_mismo_que_ordenarla_en_cada_paso():
    con_obsoletas = con_reaperturas = 0
    for semilla in range(1000):
        adyacencia, valores, inicio, objetivo = _grafo_aleatorio_con_h(semilla)
        esp = espacio_grafo_con_heuristica(adyacencia, objetivo, valores)
        donde = f"semilla {semilla}, de {inicio} a {objetivo}"
        with con_limite(5):
            res = a_estrella(esp, inicio, objetivo)
        ref = _referencia(adyacencia, valores, inicio, objetivo)

        assert res.orden_expansion == ref["orden"], donde
        assert res.generados == ref["generados"], donde
        assert res.pasos == ref["pasos"], donde  # fronteras, visitados, g, h y f de cada paso
        assert _ignoradas(res) == ref["ignoradas"], donde
        assert res.ruta == ref["ruta"], donde
        assert res.encontrada == (ref["ruta"] is not None), donde
        reabiertos = len(ref["orden"]) - len(set(ref["orden"]))
        assert any(n.startswith("Se reabri") for n in res.notas) == (reabiertos > 0), donde
        if res.encontrada:
            assert res.costo == costo_de_ruta(esp, res.ruta), donde
        con_obsoletas += bool(ref["ignoradas"])
        con_reaperturas += reabiertos > 0
    # La comparación no es vacía: hay grafos con entradas obsoletas y con reaperturas.
    assert con_obsoletas >= 50 and con_reaperturas >= 50


def test_un_solo_sorted_por_paso_registrado_y_uno_mas_tras_una_entrada_obsoleta(monkeypatch):
    llamadas = []

    def sorted_contado(iterable, *args, **kwargs):
        llamadas.append(1)
        return sorted(iterable, *args, **kwargs)

    monkeypatch.setattr(astar, "sorted", sorted_contado, raising=False)
    # Sin entradas obsoletas la cola de antes es la de después del paso anterior: una copia.
    res = a_estrella(espacio_de_ejemplo("grafo_extendido.json"), "A", "H")
    assert len(res.pasos) == 4 and len(llamadas) == 4

    # Con una entrada obsoleta extraída antes del último paso, ese paso ordena de nuevo.
    llamadas.clear()
    esp = espacio_grafo_con_heuristica(GRAFO_CON_OBSOLETA, "G", H_CON_OBSOLETA)
    res = a_estrella(esp, "S", "G")
    assert len(res.pasos) == 6 and len(_ignoradas(res)) == 1
    assert len(llamadas) == 7

    llamadas.clear()
    assert a_estrella(esp, "S", "G", registrar=False).pasos == [] and llamadas == []


# --- tope de pasos registrados ---


def test_con_tope_solo_cambian_los_pasos_y_una_nota(monkeypatch):
    esp = espacio_de_ejemplo("grafo_extendido.json")
    completo = a_estrella(esp, "A", "H")
    con_tope(monkeypatch, 2)
    res = a_estrella(esp, "A", "H")
    assert res.pasos == completo.pasos[:2]
    assert [paso.iteracion for paso in res.pasos] == [0, 1]
    assert res.notas == [nota_del_tope(2, 4)]
    assert dataclasses.replace(res, pasos=completo.pasos, notas=completo.notas) == completo
    assert res.expansiones == 4 and res.generados == 6


def test_con_tope_las_reaperturas_y_las_entradas_ignoradas_no_cambian(monkeypatch):
    esp = espacio_grafo_con_heuristica(GRAFO_CON_OBSOLETA, "G", H_CON_OBSOLETA)
    completo = a_estrella(esp, "S", "G")
    for tope in (1, 3, 5):
        con_tope(monkeypatch, tope)
        res = a_estrella(esp, "S", "G")
        assert res.pasos == completo.pasos[:tope], tope
        assert res.orden_expansion == completo.orden_expansion, tope
        # La reapertura y la entrada obsoleta ocurren pasado el tope igual que antes.
        sin_nota_del_tope = [n for n in res.notas if not n.startswith(PREFIJO_TOPE_DE_PASOS)]
        assert sin_nota_del_tope == completo.notas, tope
        assert sum(n.startswith(PREFIJO_TOPE_DE_PASOS) for n in res.notas) == 1, tope
        assert dataclasses.replace(res, pasos=completo.pasos, notas=completo.notas) == completo


def test_sin_registrar_solo_omite_los_pasos_pero_conserva_las_notas(monkeypatch):
    esp = espacio_grafo_con_heuristica(GRAFO_CON_OBSOLETA, "Z", {**H_CON_OBSOLETA, "G": 0, "Z": 0})
    con_pasos = a_estrella(esp, "S", "Z")
    sin_pasos = a_estrella(esp, "S", "Z", registrar=False)
    assert con_pasos.pasos != [] and sin_pasos.pasos == []
    assert sin_pasos.notas == con_pasos.notas
    assert dataclasses.replace(con_pasos, pasos=[]) == sin_pasos
    # Con el tope puesto tampoco hay nota del tope si no se piden los pasos.
    con_tope(monkeypatch, 1)
    assert a_estrella(esp, "S", "Z", registrar=False) == sin_pasos


def test_con_tope_no_se_arma_ningun_paso_ni_copia_de_mas(monkeypatch):
    # Pasado el tope no se construye ningún Paso ni se ordena la cola: ``sorted`` solo se usa
    # para la copia de después de cada paso que sí se guarda.
    construidos, ordenados = [], []
    original = Paso.__init__

    def contando(self, *args, **kwargs):
        construidos.append(1)
        original(self, *args, **kwargs)

    def sorted_contado(iterable, *args, **kwargs):
        ordenados.append(1)
        return sorted(iterable, *args, **kwargs)

    monkeypatch.setattr(Paso, "__init__", contando)
    monkeypatch.setattr(astar, "sorted", sorted_contado, raising=False)
    con_tope(monkeypatch, 3)
    esp = espacio_laberinto([[0] * 6 for _ in range(6)])
    res = a_estrella(esp, (0, 0), (5, 5))
    assert res.expansiones > 3
    assert len(res.pasos) == 3 and len(construidos) == 3 and len(ordenados) == 3

    construidos.clear()
    ordenados.clear()
    res = a_estrella(esp, (0, 0), (5, 5), registrar=False)
    assert res.pasos == [] and construidos == [] and ordenados == []


def _recorrido_directo(lado: int) -> list[tuple[int, int]]:
    """Por la fila 0 hasta la última columna y por ella hacia abajo: ``2 * lado - 1`` celdas."""
    return [(0, c) for c in range(lado)] + [(f, lado - 1) for f in range(1, lado)]


def test_laberinto_libre_de_20_por_20_expande_muchas_menos_celdas_que_ucs():
    # En un laberinto libre toda celda vale f = 38 (g + Manhattan): a igual f gana la de menor h,
    # la más cercana a la meta, y A* ya no recorre el laberinto entero como UCS.
    esp = espacio_laberinto([[0] * 20 for _ in range(20)])
    res = a_estrella(esp, (0, 0), (19, 19))
    assert res.encontrada is True and res.costo == 38.0
    assert res.expansiones == 39 and res.orden_expansion == _recorrido_directo(20)
    assert res.expansiones < ucs(esp, (0, 0), (19, 19)).expansiones


def test_laberinto_libre_de_100_por_100_va_directo_a_la_meta_con_ruta_optima():
    # El tiempo y la memoria de este caso se miden en test_casos_limite_busqueda.py.
    lado = 100
    esp = espacio_laberinto([[0] * lado for _ in range(lado)])
    res = a_estrella(esp, (0, 0), (lado - 1, lado - 1))
    assert res.encontrada is True
    assert len(res.ruta) == 2 * lado - 1 == 199 and res.costo == 198.0
    assert res.expansiones == 199 and res.orden_expansion == _recorrido_directo(lado)
    # Cada expansión mete a sus vecinos nuevos: dos por celda (abajo y derecha, o abajo e
    # izquierda en la última columna), una en los bordes y ninguna en la meta.
    assert res.generados == 395
    assert len(res.pasos) == 199 <= MAX_PASOS_REGISTRADOS
    assert res.notas == []  # ni tope de pasos ni entradas obsoletas


# --- costos negativos: la interfaz excluye A*, pero llamado directo termina ---


def test_ciclo_negativo_no_se_cuelga_y_lo_dice():
    esp = espacio_grafo_con_heuristica(CICLO_NEGATIVO, "C", H_DEL_CICLO)
    with con_limite(5):
        res = a_estrella(esp, "A", "C")
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.notas == [NOTA_NEGATIVO.format(origen="A", destino="B", costo=-1)]
    # Cortó antes de expandir A: no se afirma que no exista ruta.
    assert NOTA_SIN_RUTA not in res.notas
    assert res.orden_expansion == [] and res.pasos == []
    assert res.expansiones == 0 and res.generados == 1


def test_arista_negativa_corta_pero_conserva_los_pasos_ya_registrados():
    esp = espacio_grafo_con_heuristica(
        {"A": {"B": 1}, "B": {"C": -2.5}, "C": {"A": 1}}, "C", {"A": 2, "B": 1, "C": 0}
    )
    res = a_estrella(esp, "A", "C")
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.notas == [NOTA_NEGATIVO.format(origen="B", destino="C", costo="-2.5")]
    assert res.orden_expansion == ["A"]  # B no llegó a expandirse
    assert [paso.actual for paso in res.pasos] == ["A"]
    assert res.expansiones == 1
    assert res.generados == 2  # A y B; no se empujó nada de la expansión de B
    assert dataclasses.replace(res, pasos=[]) == a_estrella(esp, "A", "C", registrar=False)


def test_la_nota_de_costo_negativo_usa_los_nombres_de_estado():
    esp = espacio_grafo_con_heuristica(
        {"Ñandú": {"con espacio": -1}, "con espacio": {}}, "con espacio", {"Ñandú": 1}
    )
    res = a_estrella(esp, "Ñandú", "con espacio")
    assert res.notas == [
        "A* requiere costos no negativos: la arista Ñandú → con espacio cuesta -1"
    ]


def test_un_costo_que_no_es_un_numero_tambien_corta():
    esp = espacio_grafo_con_heuristica({"A": {"B": float("nan")}, "B": {}}, "B", {"A": 1})
    res = a_estrella(esp, "A", "B")
    assert res.encontrada is False
    assert res.notas == [NOTA_NEGATIVO.format(origen="A", destino="B", costo="nan")]


def test_una_arista_negativa_que_no_se_expande_no_detiene_la_busqueda():
    # La detección es al expandir: en un tramo al que la búsqueda no llega, o saliendo del
    # objetivo (que no se expande), un costo negativo no cambia nada.
    esp = espacio_grafo_con_heuristica(
        {"A": {"B": 1}, "B": {"A": -1}, "X": {"Y": -1}, "Y": {}}, "B", {"A": 1, "B": 0}
    )
    res = a_estrella(esp, "A", "B")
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
        valores = {n: azar.randint(0, 9) for n in nodos}
        esp = espacio_grafo_con_heuristica(adyacencia, nodos[-1], valores)
        with con_limite(5):
            res = a_estrella(esp, nodos[0], nodos[-1])
        donde = f"semilla {semilla}"
        assert res.expansiones == len(res.orden_expansion), donde
        if res.encontrada:
            assert res.ruta[0] == nodos[0] and res.ruta[-1] == nodos[-1], donde
            assert res.costo is not None and res.costo >= 0, donde
        else:
            assert res.ruta is None and res.costo is None, donde
            assert res.notas, donde


# --- registro de algoritmos ---


def test_registro_de_a_estrella():
    assert ALGORITMOS["A*"] == Algoritmo("A*", a_estrella, True, True)
    assert ALGORITMOS["A*"].requiere_heuristica is True
    # Con una arista negativa la interfaz lo excluye (diseño §5.4 y regla R06).
    assert ALGORITMOS["A*"].requiere_costos_no_negativos is True
    assert list(ALGORITMOS) == ["BFS", "DFS", "UCS", "Greedy", "A*"]


def test_el_registro_ejecuta_el_algoritmo():
    algoritmo = ALGORITMOS["A*"]
    res = algoritmo.funcion(espacio_de_ejemplo("grafo_extendido.json"), "A", "H", registrar=False)
    assert res.algoritmo == algoritmo.nombre
    assert res.ruta == ["A", "C", "F", "H"]
    with pytest.raises(ValueError, match="heurística"):
        algoritmo.funcion(espacio_grafo({"A": ["B"], "B": []}), "A", "B")


def test_actualizacion_de_padres_astar():
    # El grafo del manual §4.2 con h = 0: A* se comporta como UCS y C cambia de padre.
    adyacencia = {
        "A": {"B": 2, "C": 4}, "B": {"A": 2, "D": 3}, "C": {"A": 4, "D": 1}, "D": {"B": 3, "C": 1},
    }
    esp = espacio_grafo_con_heuristica(adyacencia, "C", {"A": 0, "B": 0, "C": 0, "D": 0})
    res = a_estrella(esp, "B", "C")
    tabla, _ = pasos_a_dataframe(res, esp)
    assert tabla["Nodo expandido"].tolist() == ["B", "A", "D", "C"]
    assert tabla["Padre"].tolist() == ["—", "B", "B", "D"]
    assert tabla["Actualización de padres"].tolist() == [
        "A: padre B, D: padre B",
        "C: padre A",
        "C: padre A → D",
        "",
    ]
    assert res.pasos[3].extra["padre"] == "D"
