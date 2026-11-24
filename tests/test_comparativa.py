"""Pruebas de la comparativa: ejecución con tiempos, tabla resumen y explicación por plantillas.

Los casos de ``grafo_extendido.json`` (A -> H, los cinco algoritmos) fijan los valores de
referencia: UCS expande 8 nodos y cuesta 9, A* expande 4 y cuesta 9, BFS y DFS cuestan 14.
Las plantillas de la explicación se prueban con resultados escritos a mano
(``resultado_busqueda``), para que cada rama tenga números controlados y un texto esperado
revisado a mano.
"""
import copy
import dataclasses
import functools
import itertools
import math
import re
import time
import tracemalloc

import pandas as pd
import pyarrow as pa
import pytest

from integradora.busqueda import ALGORITMOS, Algoritmo
from integradora.busqueda.bfs import bfs
from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import NOTA_SIN_RUTA
from integradora.comparativa.explicacion import (
    ConclusionAutomatica,
    conclusion_automatica,
    explicar,
)
from integradora.comparativa.tabla import (
    Condicion,
    comparables,
    ejecutar_comparativa,
    huella_del_problema,
    memoria_pico_kib,
    registro_de_condiciones,
    tabla_comparativa,
)
from integradora.datos.cargador import cargar_ejemplo
from integradora.datos.modelos import Heuristica, ParametrosGA
from integradora.experto.experimentos import proponer_experimento
from integradora.experto.hechos import OPCIONES_META, analizar
from integradora.experto.motor import PRIORIDADES, inferir
from tests.utiles import (
    EJEMPLOS_DE_BUSQUEDA,
    espacio_de_ejemplo,
    espacio_grafo,
    espacio_grafo_con_costos,
    espacio_laberinto,
    extremos_validos,
    problema_grafo,
    resultado_busqueda,
)

EXTENDIDO = "grafo_extendido.json"
CINCO = ["BFS", "DFS", "UCS", "Greedy", "A*"]
COLUMNAS_ESPERADAS = [
    "Algoritmo",
    "¿Encontró ruta?",
    "Ruta",
    "Costo",
    "Pasos",
    "Expansiones",
    "Generados",
    "Tiempo (ms)",
    "Memoria pico (KiB)",
]
TIPOS_ESPERADOS = {
    "Algoritmo": "object",
    "¿Encontró ruta?": "object",
    "Ruta": "object",
    "Costo": "float64",
    "Pasos": "Int64",
    "Expansiones": "int64",
    "Generados": "int64",
    "Tiempo (ms)": "float64",
    "Memoria pico (KiB)": "float64",
}
TIPOS_ARROW = {
    "Costo": pa.float64(),
    "Pasos": pa.int64(),
    "Expansiones": pa.int64(),
    "Generados": pa.int64(),
    "Tiempo (ms)": pa.float64(),
    "Memoria pico (KiB)": pa.float64(),
}


@pytest.fixture(scope="module")
def extendido():
    """Los cinco algoritmos en ``grafo_extendido.json``, de A a H, ya medidos."""
    return ejecutar_comparativa(espacio_de_ejemplo(EXTENDIDO), "A", "H", CINCO)


def inferencia_extendida(meta="menor_costo", prioridad="garantia"):
    """Lo que el sistema experto recomienda para ``grafo_extendido.json`` hacia H."""
    return inferir(analizar(cargar_ejemplo(EXTENDIDO).problema, "H"), meta, prioridad)


def sin_ruta(algoritmo="UCS", notas=(NOTA_SIN_RUTA,)):
    """Una búsqueda que agotó (por defecto) la frontera sin llegar al objetivo."""
    return resultado_busqueda(algoritmo, expansiones=5, generados=7, notas=list(notas))


def encontrado(algoritmo, costo, pasos=2, expansiones=1):
    """Una búsqueda que encontró una ruta de ``pasos`` aristas y ``costo``."""
    ruta = [f"N{i}" for i in range(pasos + 1)]
    return resultado_busqueda(algoritmo, ruta, costo, expansiones=expansiones)


# ---------------------------------------------------------------------------
# ejecutar_comparativa: orden, validación y tiempos
# ---------------------------------------------------------------------------

def espiar(monkeypatch, nombres):
    """Cada llamada a los algoritmos de ``nombres`` anota su ``registrar``; todo lo demás igual."""
    llamadas = {nombre: [] for nombre in nombres}
    for nombre in nombres:
        original = ALGORITMOS[nombre]

        def espia(espacio, inicio, objetivo, registrar=True, *, _f=original.funcion, _n=nombre):
            llamadas[_n].append(registrar)
            return _f(espacio, inicio, objetivo, registrar=registrar)

        monkeypatch.setitem(ALGORITMOS, nombre, dataclasses.replace(original, funcion=espia))
    return llamadas


def instalar_falso(monkeypatch, duraciones):
    """Registra ``Falso`` y le pone un reloj controlado.

    Cada corrida sin registro avanza el reloj lo que diga la siguiente de ``duraciones``;
    la que registra pasos no lo mueve. La del registro devuelve ``expansiones=1`` y las
    demás ``expansiones=2``. Devuelve la lista de los ``registrar`` de cada llamada.
    """
    reloj = {"ahora": 0.0}
    pendientes = iter(duraciones)
    llamadas = []

    def falso(espacio, inicio, objetivo, registrar=True):
        llamadas.append(registrar)
        if registrar:
            return resultado_busqueda("Falso", ["A"], 0.0, expansiones=1)
        reloj["ahora"] += next(pendientes)
        return resultado_busqueda("Falso", ["A"], 0.0, expansiones=2)

    monkeypatch.setattr(time, "perf_counter", lambda: reloj["ahora"])
    monkeypatch.setitem(ALGORITMOS, "Falso", Algoritmo("Falso", falso, False))
    return llamadas


def test_tiempos(monkeypatch):
    llamadas = espiar(monkeypatch, CINCO)
    resultados = ejecutar_comparativa(espacio_de_ejemplo(EXTENDIDO), "A", "H", CINCO)
    for nombre in CINCO:
        # La corrida que registra va primero (y calienta); luego las 20 cronometradas y,
        # al final y aparte, la de la memoria.
        assert llamadas[nombre] == [True] + [False] * 20 + [False]
    for res in resultados:
        assert isinstance(res.tiempo_s, float) and res.tiempo_s > 0
        assert len(res.pasos) > 0  # el resultado devuelto es el de la corrida que registra
        assert not any(nota.startswith("Tiempo") for nota in res.notas)


def test_los_resultados_van_en_el_orden_pedido_y_sin_duplicados(monkeypatch):
    llamadas = espiar(monkeypatch, ["A*", "BFS", "UCS"])
    espacio = espacio_de_ejemplo(EXTENDIDO)
    resultados = ejecutar_comparativa(espacio, "A", "H", ["A*", "BFS", "A*", "UCS", "BFS"], 2)
    assert [res.algoritmo for res in resultados] == ["A*", "BFS", "UCS"]
    assert all(llamada == [True, False, False, False] for llamada in llamadas.values())
    assert ejecutar_comparativa(espacio, "A", "H", []) == []


def test_un_algoritmo_desconocido_lanza_antes_de_correr_nada(monkeypatch):
    llamadas = espiar(monkeypatch, ["BFS"])
    with pytest.raises(ValueError, match="Dijkstra") as error:
        ejecutar_comparativa(espacio_de_ejemplo(EXTENDIDO), "A", "H", ["BFS", "Dijkstra"])
    assert "BFS, DFS, UCS, Greedy, A*" in str(error.value)
    assert llamadas["BFS"] == []


@pytest.mark.parametrize("repeticiones", [0, -1])
def test_repeticiones_menores_que_uno_lanzan(repeticiones):
    with pytest.raises(ValueError, match="repeticiones"):
        ejecutar_comparativa(espacio_de_ejemplo(EXTENDIDO), "A", "H", ["BFS"], repeticiones)


def test_el_error_de_un_algoritmo_se_propaga():
    # Greedy sin h(n) lanza ValueError: la comparativa no lo oculta (la interfaz lo aísla).
    with pytest.raises(ValueError, match="heurística"):
        ejecutar_comparativa(espacio_de_ejemplo("grafo_lista.json"), "A", "H", ["BFS", "Greedy"])


@pytest.mark.parametrize(
    "duraciones, mediana",
    [
        ([0.001, 0.100, 0.002, 0.003, 0.002], 0.002),  # impar: el valor atípico no cuenta
        ([0.004, 0.001, 0.003, 0.002], 0.0025),  # par: el promedio de los dos del medio
    ],
)
def test_el_tiempo_es_la_mediana(monkeypatch, duraciones, mediana):
    instalar_falso(monkeypatch, duraciones)
    [res] = ejecutar_comparativa(
        None, "A", "B", ["Falso"], repeticiones=len(duraciones), medir_memoria=False
    )
    assert res.tiempo_s == pytest.approx(mediana)
    assert res.expansiones == 1  # el resultado es el de la corrida que registra
    assert res.notas == []


@pytest.mark.parametrize(
    "duracion, presupuesto, corridas, limite",
    [
        (10.0, 2.0, 3, "2"),  # cada corrida pasa del límite, pero se hacen al menos 3
        (0.5, 2.0, 5, "2"),  # 5 x 0.5 = 2.5 supera el límite; 4 x 0.5 = 2 no lo supera
        (1.0, 3.0, 4, "3"),  # 3 x 1 = 3 no supera el límite: hace falta una cuarta
        (0.2, 0.5, 3, "0.5"),  # el límite se escribe con formatear_numero
    ],
)
def test_el_presupuesto_corta_las_repeticiones(
    monkeypatch, duracion, presupuesto, corridas, limite
):
    llamadas = instalar_falso(monkeypatch, itertools.repeat(duracion))
    [res] = ejecutar_comparativa(
        None, "A", "B", ["Falso"], presupuesto_s=presupuesto, medir_memoria=False
    )
    assert llamadas == [True] + [False] * corridas
    assert res.notas == [f"Tiempo: mediana de {corridas} corridas (límite de {limite} s)"]
    assert res.tiempo_s == pytest.approx(duracion)


def test_con_menos_de_tres_repeticiones_no_hay_nota(monkeypatch):
    llamadas = instalar_falso(monkeypatch, itertools.repeat(10.0))
    [res] = ejecutar_comparativa(None, "A", "B", ["Falso"], repeticiones=2, medir_memoria=False)
    assert llamadas == [True, False, False]
    assert res.notas == []


def test_la_nota_de_tiempo_va_despues_de_las_del_algoritmo():
    espacio = espacio_de_ejemplo(EXTENDIDO)  # BFS anota "minimiza pasos, no costo" aquí
    [res] = ejecutar_comparativa(espacio, "A", "H", ["BFS"], presupuesto_s=0)
    assert res.notas == [
        "BFS minimiza pasos, no costo",
        "Tiempo: mediana de 3 corridas (límite de 0 s)",
    ]


def test_el_tiempo_nunca_es_cero(monkeypatch):
    instalar_falso(monkeypatch, itertools.repeat(0.0))  # un reloj que no avanza
    [res] = ejecutar_comparativa(None, "A", "B", ["Falso"], medir_memoria=False)
    assert res.tiempo_s > 0


# ---------------------------------------------------------------------------
# tabla_comparativa
# ---------------------------------------------------------------------------

def test_tabla_columnas_y_valores(extendido):
    tabla = tabla_comparativa(extendido)
    assert list(tabla.columns) == COLUMNAS_ESPERADAS
    filas = tabla.set_index("Algoritmo")
    assert filas.loc["UCS", "Costo"] == 9.0
    assert filas.loc["UCS", "Expansiones"] == 8
    assert filas.loc["BFS", "Costo"] == 14.0


def test_tabla_del_caso_extendido_completa(extendido):
    tabla = tabla_comparativa(extendido)
    ruta_corta = "A → C → F → H"
    ruta_de_pasos = "A → B → E → H"
    assert tabla.drop(columns=["Tiempo (ms)", "Memoria pico (KiB)"]).to_dict("records") == [
        {"Algoritmo": "BFS", "¿Encontró ruta?": "Sí", "Ruta": ruta_de_pasos, "Costo": 14.0,
         "Pasos": 3, "Expansiones": 8, "Generados": 8},
        {"Algoritmo": "DFS", "¿Encontró ruta?": "Sí", "Ruta": ruta_de_pasos, "Costo": 14.0,
         "Pasos": 3, "Expansiones": 6, "Generados": 7},
        {"Algoritmo": "UCS", "¿Encontró ruta?": "Sí", "Ruta": ruta_corta, "Costo": 9.0,
         "Pasos": 3, "Expansiones": 8, "Generados": 11},
        {"Algoritmo": "Greedy", "¿Encontró ruta?": "Sí", "Ruta": ruta_corta, "Costo": 9.0,
         "Pasos": 3, "Expansiones": 4, "Generados": 6},
        {"Algoritmo": "A*", "¿Encontró ruta?": "Sí", "Ruta": ruta_corta, "Costo": 9.0,
         "Pasos": 3, "Expansiones": 4, "Generados": 6},
    ]
    assert (tabla["Tiempo (ms)"] > 0).all()


def test_tabla_tiempo_en_milisegundos():
    medido = resultado_busqueda("BFS", ["A"], 0.0, tiempo_s=0.0025)
    tabla = tabla_comparativa([medido, resultado_busqueda("DFS", ["A"], 0.0)])
    assert tabla.loc[0, "Tiempo (ms)"] == pytest.approx(2.5)
    assert math.isnan(tabla.loc[1, "Tiempo (ms)"])  # sin medir


def test_tabla_fila_sin_ruta():
    tabla = tabla_comparativa([encontrado("BFS", 4.0), sin_ruta()])
    fila = tabla.iloc[1]
    assert fila["¿Encontró ruta?"] == "No"
    assert fila["Ruta"] == "—"
    assert math.isnan(fila["Costo"])
    assert pd.isna(fila["Pasos"])
    assert (fila["Expansiones"], fila["Generados"]) == (5, 7)
    assert tabla.iloc[0]["¿Encontró ruta?"] == "Sí"


def test_tabla_conserva_el_orden_pedido(extendido):
    tabla = tabla_comparativa(list(reversed(extendido)))
    assert tabla["Algoritmo"].tolist() == ["A*", "Greedy", "UCS", "DFS", "BFS"]


def test_tabla_tipos_de_columnas_con_ruta_sin_ruta_y_vacia(extendido):
    for resultados in (extendido, [sin_ruta()], [encontrado("BFS", 1.0), sin_ruta()], []):
        tabla = tabla_comparativa(resultados)
        assert tabla.dtypes.astype(str).to_dict() == TIPOS_ESPERADOS
        assert list(tabla.columns) == COLUMNAS_ESPERADAS
    assert len(tabla_comparativa([])) == 0


def test_tabla_se_serializa_con_arrow(extendido):
    """``st.dataframe`` pasa por Arrow: los tipos no se mezclan con filas sin ruta ni sin filas."""
    for resultados in (extendido, [sin_ruta()], [*extendido, sin_ruta()], []):
        tabla = pa.Table.from_pandas(tabla_comparativa(resultados))  # no debe lanzar
        assert {nombre: tabla.schema.field(nombre).type for nombre in TIPOS_ARROW} == TIPOS_ARROW
    assert pa.Table.from_pandas(tabla_comparativa([sin_ruta()]))["Pasos"].null_count == 1


def test_ruta_larga_de_un_laberinto_se_abrevia():
    res = bfs(espacio_laberinto([[0] * 20 for _ in range(20)]), (0, 0), (19, 19))
    assert len(res.ruta) == 39
    partes = tabla_comparativa([res]).loc[0, "Ruta"].split(" → ")
    nombres = [f"({fila}, {columna})" for fila, columna in res.ruta]
    assert len(partes) == 21 and partes[10] == "…"
    assert partes[:10] == nombres[:10] and partes[11:] == nombres[-10:]
    assert tabla_comparativa([res]).loc[0, "Pasos"] == 38


def test_ruta_corta_de_un_laberinto_no_se_abrevia():
    res = bfs(espacio_laberinto([[0] * 20 for _ in range(20)]), (0, 0), (0, 2))
    assert tabla_comparativa([res]).loc[0, "Ruta"] == "(0, 0) → (0, 1) → (0, 2)"


@pytest.mark.parametrize(
    "estados, esperada",
    [
        (25, " → ".join(f"S{i}" for i in range(25))),
        (
            26,
            " → ".join(f"S{i}" for i in range(10))
            + " → … → "
            + " → ".join(f"S{i}" for i in range(16, 26)),
        ),
    ],
)
def test_la_ruta_se_abrevia_a_partir_de_25_estados(estados, esperada):
    ruta = [f"S{i}" for i in range(estados)]
    tabla = tabla_comparativa([resultado_busqueda("BFS", ruta, float(estados - 1))])
    assert tabla.loc[0, "Ruta"] == esperada
    assert tabla.loc[0, "Pasos"] == estados - 1  # cuenta las aristas aunque el texto se abrevie


# ---------------------------------------------------------------------------
# explicar: el caso de grafo_extendido.json
# ---------------------------------------------------------------------------

TEXTO_EXTENDIDO = (
    "A* expandió 4 nodos y UCS expandió 8, con el mismo costo (9). "
    "UCS garantiza que 9 es el costo óptimo.\n\n"
    "BFS minimiza el número de pasos (3), pero su costo (14) es mayor que el óptimo (9). "
    "DFS no garantiza ni pocos pasos ni bajo costo: su costo (14) es mayor que el óptimo (9). "
    "Greedy expandió 4 nodos y su costo (9) es el óptimo, "
    "aunque se guía solo por h(n) y no lo garantiza.\n\n"
    "El sistema experto recomendó UCS y A*. "
    "R11: UCS siempre encuentra la ruta de menor costo, porque expande primero lo más barato. "
    "R11b: Con una heurística admisible, A* también garantiza el menor costo y suele expandir "
    "menos nodos que UCS. "
    "Advertencia: BFS y DFS no garantizan el menor costo porque no tienen en cuenta los costos "
    "de las aristas."
)


def test_explicacion(extendido):
    texto = explicar(extendido)
    assert "A* expandió 4 nodos y UCS expandió 8, con el mismo costo (9)." in texto
    assert "su costo (14) es mayor que el óptimo (9)" in texto


def test_explicacion_cita_reglas(extendido):
    inferencia = inferencia_extendida()
    texto = explicar(extendido, inferencia)
    assert "R11" in texto
    for traza in inferencia.traza:
        recomendo = traza.regla_id in ("R11", "R11b")
        assert (f"{traza.regla_id}: {traza.razon}" in texto) == recomendo, traza.regla_id


def test_explicacion_completa_del_caso_extendido(extendido):
    assert explicar(extendido, inferencia_extendida()) == TEXTO_EXTENDIDO
    # Sin inferencia es el mismo texto sin su último párrafo.
    assert explicar(extendido) == "\n\n".join(TEXTO_EXTENDIDO.split("\n\n")[:2])


def test_explicacion_es_determinista_y_no_modifica_sus_entradas(extendido):
    inferencia = inferencia_extendida()
    antes = copy.deepcopy((extendido, inferencia))
    assert explicar(extendido, inferencia) == explicar(extendido, inferencia)
    assert (extendido, inferencia) == antes


def test_las_advertencias_solo_son_de_los_algoritmos_comparados(extendido):
    inferencia = inferencia_extendida()
    solo_optimos = [res for res in extendido if res.algoritmo in ("UCS", "A*")]
    assert "Advertencia" not in explicar(solo_optimos, inferencia)  # BFS y DFS no se compararon
    solo_bfs = [res for res in extendido if res.algoritmo == "BFS"]
    assert explicar(solo_bfs, inferencia).endswith(
        "Advertencia: BFS y DFS no garantizan el menor costo porque no tienen en cuenta "
        "los costos de las aristas."
    )


def test_una_advertencia_que_ya_es_la_razon_de_una_regla_citada_no_se_repite(extendido):
    # R12 recomienda BFS y a la vez advierte sobre BFS con la misma razón.
    inferencia = inferencia_extendida("menos_pasos")
    razon = next(t.razon for t in inferencia.traza if t.regla_id == "R12")
    texto = explicar(extendido, inferencia)
    assert f"R12: {razon}" in texto
    assert texto.count(razon) == 1
    assert "Advertencia" not in texto


def test_sin_recomendacion_lo_dice():
    inferencia = inferencia_extendida("ruta_cualquiera", "garantia")
    assert inferencia.recomendados == []
    texto = explicar([encontrado("DFS", 5.0)], inferencia)
    assert texto.endswith(
        "El sistema experto no recomendó ningún algoritmo para esta meta y prioridad."
    )


# ---------------------------------------------------------------------------
# explicar: lo que no se puede afirmar
# ---------------------------------------------------------------------------

def test_sin_ucs_ni_a_estrella_admisible_no_hay_optimo(extendido):
    sin_ucs = [res for res in extendido if res.algoritmo != "UCS"]
    texto = explicar(sin_ucs)
    assert "óptimo" not in texto
    assert "su costo (14) es mayor que el menor costo encontrado (9)" in texto
    assert "A* expandió 4 nodos y encontró un costo de 9, sin garantía" in texto


def test_con_a_estrella_admisible_sin_ucs_si_hay_optimo(extendido):
    sin_ucs = [res for res in extendido if res.algoritmo != "UCS"]
    texto = explicar(sin_ucs, inferencia_extendida())
    assert "A* expandió 4 nodos y encontró el costo óptimo (9)" in texto
    assert "su heurística es admisible." in texto
    assert "su costo (14) es mayor que el óptimo (9)" in texto


# Un grafo donde h sobreestima en B: A* llega a G por la arista directa (costo 5) antes de
# probar A -> B -> G (costo 2), que es lo que encuentra UCS.
ADYACENCIA_INADMISIBLE = {"A": {"B": 1, "G": 5}, "B": {"G": 1}, "G": {}}
H_INADMISIBLE = {"A": 0.0, "B": 10.0, "G": 0.0}


def comparar_con_h_inadmisible(algoritmos):
    """Los resultados de ``algoritmos`` de A a G y lo que el sistema experto opina del problema."""
    problema = problema_grafo(ADYACENCIA_INADMISIBLE, heuristica=Heuristica("G", H_INADMISIBLE))
    resultados = ejecutar_comparativa(crear_espacio(problema), "A", "G", algoritmos, repeticiones=1)
    return resultados, inferir(analizar(problema, "G"), "menor_costo", "garantia")


def test_a_estrella_peor_que_ucs_lo_dice_con_todas_sus_letras():
    resultados, inferencia = comparar_con_h_inadmisible(["UCS", "A*"])
    assert [(res.algoritmo, res.costo, res.expansiones) for res in resultados] == [
        ("UCS", 2.0, 3),
        ("A*", 5.0, 2),
    ]
    assert inferencia.hechos["heuristica_admisible"] is False
    assert explicar(resultados, inferencia) == (
        "A* expandió 2 nodos y UCS expandió 3, pero A* encontró un costo mayor (5) que el "
        "óptimo de UCS (2): su heurística sobreestima la distancia real en algún nodo "
        "(no es admisible) y por eso no garantiza el menor costo.\n\n"
        "El sistema experto recomendó UCS. "
        "R11: UCS siempre encuentra la ruta de menor costo, porque expande primero lo más barato. "
        "Advertencia: A* no garantiza ruta óptima: la heurística sobreestima la distancia real "
        "en algún nodo (no es admisible)."
    )


def test_a_estrella_sola_con_heuristica_inadmisible_no_afirma_el_optimo():
    resultados, inferencia = comparar_con_h_inadmisible(["A*"])
    texto = explicar(resultados, inferencia)
    assert texto.startswith(
        "A* expandió 2 nodos y encontró un costo de 5, sin garantía de que sea el menor: "
        "su heurística no es admisible."
    )
    assert "óptimo" not in texto


def test_con_costos_negativos_ucs_no_certifica_el_optimo():
    # UCS saca G (costo 5) antes de ver la arista Z -> G de -3: el costo real mínimo es 2.
    adyacencia = {"A": {"G": 5, "Z": 5}, "Z": {"G": -3}, "G": {}}
    [res] = ejecutar_comparativa(espacio_grafo_con_costos(adyacencia), "A", "G", ["UCS"], 1)
    assert res.encontrada and res.costo == 5.0
    inferencia = inferir(analizar(problema_grafo(adyacencia), "G"), "menor_costo", "garantia")
    texto = explicar([res], inferencia)
    assert texto.startswith("UCS expandió 2 nodos y encontró un costo de 5.")
    assert "óptimo" not in texto


# ---------------------------------------------------------------------------
# explicar: cada rama de las plantillas, con su texto esperado
# ---------------------------------------------------------------------------

CASOS_DE_PLANTILLAS = {
    "vacia": ([], "No se ejecutó ningún algoritmo."),
    "ucs_solo": (
        [encontrado("UCS", 9.0, 3, 8)],
        "UCS expandió 8 nodos y encontró el costo óptimo (9).",
    ),
    "a_estrella_sola": (
        [encontrado("A*", 9.0, 3, 4)],
        "A* expandió 4 nodos y encontró un costo de 9, sin garantía de que sea el menor: "
        "no se verificó que su heurística sea admisible.",
    ),
    "bfs_solo": (
        [encontrado("BFS", 14.0, 3, 8)],
        "BFS minimiza el número de pasos (3) y encontró una ruta de costo 14; "
        "con un solo resultado no hay con qué comparar el costo.",
    ),
    "dfs_solo_con_un_paso": (
        [encontrado("DFS", 5.0, 1)],
        "DFS encontró una ruta de 1 paso y costo 5; con un solo resultado no hay con qué "
        "compararla.",
    ),
    "greedy_solo": (
        [encontrado("Greedy", 5.0, 2)],
        "Greedy encontró una ruta de 2 pasos y costo 5; con un solo resultado no hay con qué "
        "compararla.",
    ),
    "ucs_y_a_estrella_con_las_mismas_expansiones": (
        [encontrado("UCS", 9.0, 3, 8), encontrado("A*", 9.0, 3, 8)],
        "A* y UCS expandieron 8 nodos cada uno, con el mismo costo (9). "
        "UCS garantiza que 9 es el costo óptimo.",
    ),
    "un_nodo_en_singular": (
        [encontrado("UCS", 0.0, 0, 3), encontrado("A*", 0.0, 0, 1)],
        "A* expandió 1 nodo y UCS expandió 3, con el mismo costo (0). "
        "UCS garantiza que 0 es el costo óptimo.",
    ),
    "mismo_costo_con_ruido_de_coma_flotante": (
        [encontrado("UCS", 0.1 + 0.2, 2, 6), encontrado("A*", 0.3, 2, 4)],
        "A* expandió 4 nodos y UCS expandió 6, con el mismo costo (0.3). "
        "UCS garantiza que 0.3 es el costo óptimo.",
    ),
    "a_estrella_peor_que_ucs": (
        [encontrado("UCS", 9.0, 3, 8), encontrado("A*", 11.0, 2, 4)],
        "A* expandió 4 nodos y UCS expandió 8, pero A* encontró un costo mayor (11) que el "
        "óptimo de UCS (9): su heurística sobreestima la distancia real en algún nodo "
        "(no es admisible) y por eso no garantiza el menor costo.",
    ),
    "a_estrella_mejor_que_ucs_no_certifica_nada": (
        [encontrado("UCS", 9.0, 3, 8), encontrado("A*", 7.0, 2, 4)],
        "A* expandió 4 nodos y UCS expandió 8, pero con costos distintos: A* encontró 7 y "
        "UCS 9.",
    ),
    "bfs_con_el_costo_optimo": (
        [encontrado("BFS", 3.0, 3, 9), encontrado("UCS", 3.0, 3, 8)],
        "UCS expandió 8 nodos y encontró el costo óptimo (3).\n\n"
        "BFS minimiza el número de pasos (3) y su costo (3) es el óptimo.",
    ),
    "dfs_con_el_costo_optimo_y_greedy_peor": (
        [
            encontrado("UCS", 9.0, 3, 8),
            encontrado("DFS", 9.0, 3, 6),
            encontrado("Greedy", 12.0, 4, 5),
        ],
        "UCS expandió 8 nodos y encontró el costo óptimo (9).\n\n"
        "DFS no garantiza ni pocos pasos ni bajo costo, aunque esta vez su costo (9) es el "
        "óptimo. Greedy expandió 5 nodos, pero su costo (12) es mayor que el óptimo (9): "
        "se guía solo por h(n) y no garantiza el menor costo.",
    ),
    "sin_ucs_ni_a_estrella_se_compara_con_el_menor_encontrado": (
        [
            encontrado("BFS", 14.0, 3, 8),
            encontrado("DFS", 14.0, 3, 6),
            encontrado("Greedy", 12.0, 4, 4),
        ],
        "BFS minimiza el número de pasos (3), pero su costo (14) es mayor que el menor costo "
        "encontrado (12). DFS no garantiza ni pocos pasos ni bajo costo: su costo (14) es "
        "mayor que el menor costo encontrado (12). Greedy expandió 4 nodos y su costo (12) es "
        "el menor costo encontrado, aunque se guía solo por h(n) y no lo garantiza.",
    ),
    "un_algoritmo_que_no_conoce_la_plantilla": (
        [encontrado("UCS", 9.0, 3, 8), encontrado("Otro", 9.0), encontrado("Otro2", 12.0)],
        "UCS expandió 8 nodos y encontró el costo óptimo (9).\n\n"
        "El costo de Otro (9) es el óptimo. El costo de Otro2 (12) es mayor que el óptimo (9).",
    ),
    "ucs_mas_caro_que_otro_no_certifica_nada": (
        [encontrado("UCS", 9.0, 3, 8), encontrado("BFS", 7.0, 2, 5)],
        "UCS expandió 8 nodos y encontró un costo de 9.\n\n"
        "BFS minimiza el número de pasos (2) y su costo (7) es el menor costo encontrado.",
    ),
    "algunos_sin_ruta_y_el_resto_con_ruta": (
        [encontrado("BFS", 5.0, 1), sin_ruta("UCS", ["UCS requiere costos no negativos"]),
         sin_ruta("A*", ["A* requiere costos no negativos"])],
        "BFS minimiza el número de pasos (1) y encontró una ruta de costo 5; con un solo "
        "resultado no hay con qué comparar el costo. UCS y A* no encontraron ruta "
        "(ver sus notas).",
    ),
    "uno_solo_sin_ruta_entre_varios": (
        [encontrado("BFS", 5.0, 1), encontrado("DFS", 5.0, 1), sin_ruta("UCS", [])],
        "BFS minimiza el número de pasos (1) y su costo (5) es el menor costo encontrado. "
        "DFS no garantiza ni pocos pasos ni bajo costo, aunque esta vez su costo (5) es el "
        "menor costo encontrado. UCS no encontró ruta (ver sus notas).",
    ),
    "una_sola_agoto_la_busqueda": (
        [sin_ruta("BFS")],
        "BFS no encontró ruta: no existe ruta del inicio al objetivo.",
    ),
    "ninguna_encontro_ruta_y_alguna_agoto_la_busqueda": (
        [sin_ruta("BFS"), sin_ruta("UCS", ["UCS requiere costos no negativos"])],
        "Ningún algoritmo encontró ruta: no existe ruta del inicio al objetivo.",
    ),
    "una_sola_sin_ruta_por_otra_causa": (
        [sin_ruta("UCS", ["UCS requiere costos no negativos"])],
        "UCS no encontró ruta, pero eso no prueba que no exista: revisa sus notas para ver "
        "la causa.",
    ),
    "ninguna_encontro_ruta_por_otra_causa": (
        [sin_ruta("UCS", ["UCS requiere costos no negativos"]),
         sin_ruta("A*", ["A* requiere costos no negativos"])],
        "Ningún algoritmo encontró ruta, pero eso no prueba que no exista: revisa sus notas "
        "para ver la causa.",
    ),
}


@pytest.mark.parametrize(
    "resultados, esperado", CASOS_DE_PLANTILLAS.values(), ids=CASOS_DE_PLANTILLAS
)
def test_plantillas_de_la_explicacion(resultados, esperado):
    assert explicar(resultados) == esperado


def test_sin_ruta():
    espacio = espacio_grafo({"A": ["B"], "B": [], "C": []})  # C no se alcanza desde A
    resultados = ejecutar_comparativa(espacio, "A", "C", ["BFS", "DFS", "UCS"], repeticiones=2)
    assert not any(res.encontrada for res in resultados)
    assert "no existe ruta" in explicar(resultados)


def test_sin_ruta_por_un_costo_negativo_no_afirma_que_no_existe():
    adyacencia = {"A": {"B": -1, "C": 4}, "B": {"A": -1}, "C": {}}
    espacio = espacio_grafo_con_costos(adyacencia)
    [res] = ejecutar_comparativa(espacio, "A", "C", ["UCS"], repeticiones=1)
    assert not res.encontrada and NOTA_SIN_RUTA not in res.notas
    texto = explicar([res])
    assert "no existe ruta" not in texto.lower()
    assert "revisa sus notas" in texto


# ---------------------------------------------------------------------------
# De punta a punta: todos los ejemplos de búsqueda
# ---------------------------------------------------------------------------

@functools.cache
def comparativa_del_ejemplo(ejemplo):
    """Todo lo que el sistema experto da por compatible, ejecutado en el ejemplo."""
    problema = cargar_ejemplo(ejemplo).problema
    inicio, objetivo = extremos_validos(problema)
    compatibles = inferir(analizar(problema, objetivo), "menor_costo", "garantia").compatibles
    return problema, objetivo, ejecutar_comparativa(
        crear_espacio(problema), inicio, objetivo, compatibles
    )


@pytest.mark.parametrize("prioridad", PRIORIDADES)
@pytest.mark.parametrize("meta", OPCIONES_META["grafo"])
@pytest.mark.parametrize("ejemplo", EJEMPLOS_DE_BUSQUEDA)
def test_cada_ejemplo_se_compara_y_se_explica(ejemplo, meta, prioridad):
    problema, objetivo, resultados = comparativa_del_ejemplo(ejemplo)
    assert [res.algoritmo for res in resultados][:2] == ["BFS", "DFS"]
    assert all(res.tiempo_s > 0 for res in resultados)

    tabla = tabla_comparativa(resultados)
    assert list(tabla.columns) == COLUMNAS_ESPERADAS
    pa.Table.from_pandas(tabla)  # no debe lanzar

    texto = explicar(resultados, inferir(analizar(problema, objetivo), meta, prioridad))
    assert texto and not re.search(r"\b(None|nan|inf)\b", texto, re.IGNORECASE)


# ---------------------------------------------------------------------------
# Memoria pico (complementaria al tiempo)
# ---------------------------------------------------------------------------

def test_memoria_pico_positiva_y_no_cambia_resultados():
    espacio = espacio_de_ejemplo(EXTENDIDO)
    antes = bfs(espacio, "A", "H")
    kib = memoria_pico_kib(lambda: bfs(espacio, "A", "H"))
    assert isinstance(kib, float) and kib > 0
    assert bfs(espacio, "A", "H") == antes  # medir no altera lo que calcula el algoritmo
    assert not tracemalloc.is_tracing()  # y no deja tracemalloc encendido


def test_memoria_pico_crece_con_el_problema():
    chico = espacio_laberinto([[0] * 5 for _ in range(5)])
    grande = espacio_laberinto([[0] * 40 for _ in range(40)])
    kib_chico = memoria_pico_kib(lambda: bfs(chico, (0, 0), (4, 4), registrar=False))
    kib_grande = memoria_pico_kib(lambda: bfs(grande, (0, 0), (39, 39), registrar=False))
    assert kib_grande > kib_chico > 0


def test_memoria_pico_no_apaga_un_tracemalloc_que_ya_estaba_encendido():
    tracemalloc.start()
    try:
        assert memoria_pico_kib(lambda: [0] * 1000) > 0
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()


def test_memoria_pico_propaga_el_error_y_apaga_tracemalloc():
    with pytest.raises(ZeroDivisionError):
        memoria_pico_kib(lambda: 1 / 0)
    assert not tracemalloc.is_tracing()


def test_la_comparativa_mide_la_memoria_de_cada_algoritmo(extendido):
    assert all(res.memoria_kib is not None and res.memoria_kib > 0 for res in extendido)


def test_sin_medir_memoria_el_resultado_no_la_trae(monkeypatch):
    llamadas = espiar(monkeypatch, ["BFS"])
    [res] = ejecutar_comparativa(
        espacio_de_ejemplo(EXTENDIDO), "A", "H", ["BFS"], 3, medir_memoria=False
    )
    assert res.memoria_kib is None
    assert llamadas["BFS"] == [True, False, False, False]  # sin la corrida de la memoria


def test_la_corrida_de_la_memoria_no_cuenta_para_el_tiempo(monkeypatch):
    # La del registro, las 3 cronometradas del presupuesto y, aparte, la de la memoria: esa
    # no mueve el reloj, así que la mediana sale solo de las cronometradas.
    llamadas = instalar_falso(monkeypatch, itertools.repeat(0.5))
    [res] = ejecutar_comparativa(None, "A", "B", ["Falso"], presupuesto_s=0.5)
    assert llamadas == [True] + [False] * 3 + [False]
    assert res.tiempo_s == pytest.approx(0.5)
    assert res.memoria_kib is not None and res.memoria_kib >= 0


def test_tabla_incluye_memoria(extendido):
    tabla = tabla_comparativa(extendido)
    assert tabla.columns[-1] == "Memoria pico (KiB)"
    assert (tabla["Memoria pico (KiB)"] > 0).all()
    assert tabla["Memoria pico (KiB)"].tolist() == [res.memoria_kib for res in extendido]
    # Un resultado sin medir deja la celda vacía, no un cero.
    sin_medir = tabla_comparativa([resultado_busqueda("BFS", ["A"], 0.0)])
    assert math.isnan(sin_medir.loc[0, "Memoria pico (KiB)"])


# ---------------------------------------------------------------------------
# huella del problema y comparables
# ---------------------------------------------------------------------------

def test_la_comparativa_anota_inicio_objetivo_y_huella(extendido):
    assert {(res.inicio, res.objetivo) for res in extendido} == {("A", "H")}
    huellas = {res.huella for res in extendido}
    assert len(huellas) == 1 and isinstance(huellas.pop(), str)


def test_la_huella_distingue_problemas_con_los_mismos_extremos():
    lista, extendido = espacio_de_ejemplo("grafo_lista.json"), espacio_de_ejemplo(EXTENDIDO)
    # Los dos tienen A y H: solo la huella los distingue.
    assert huella_del_problema(lista) != huella_del_problema(extendido)
    assert huella_del_problema(extendido) == huella_del_problema(espacio_de_ejemplo(EXTENDIDO))
    # Un costo distinto es otro problema; un laberinto con una pared de más, también.
    costos = espacio_grafo_con_costos({"A": {"B": 1}, "B": {}})
    assert huella_del_problema(costos) != huella_del_problema(
        espacio_grafo_con_costos({"A": {"B": 2}, "B": {}})
    )
    assert huella_del_problema(espacio_laberinto([[0, 0], [0, 0]])) != huella_del_problema(
        espacio_laberinto([[0, 0], [1, 0]])
    )
    assert huella_del_problema(None) is None  # sin espacio no hay con qué calcularla


def test_comparables_acepta_los_resultados_de_una_misma_comparativa(extendido):
    assert comparables(extendido) == (True, [])
    assert comparables(extendido[:1]) == (True, [])  # uno solo no mezcla nada


def test_comparables_rechaza_problemas_distintos():
    de_lista = ejecutar_comparativa(espacio_de_ejemplo("grafo_lista.json"), "A", "H", ["BFS"], 1)
    de_extendido = ejecutar_comparativa(espacio_de_ejemplo(EXTENDIDO), "A", "H", ["UCS"], 1)
    ok, motivos = comparables([*de_lista, *de_extendido])
    assert not ok
    assert len(motivos) == 1 and "problemas distintos" in motivos[0]


def test_comparables_rechaza_objetivos_distintos():
    espacio = espacio_de_ejemplo(EXTENDIDO)
    hacia_h = ejecutar_comparativa(espacio, "A", "H", ["UCS"], 1)
    hacia_g = ejecutar_comparativa(espacio, "A", "G", ["BFS"], 1)
    ok, motivos = comparables([*hacia_h, *hacia_g])
    assert not ok
    assert any("objetivos distintos" in m and "H" in m and "G" in m for m in motivos)


def test_comparables_rechaza_inicios_distintos():
    espacio = espacio_de_ejemplo(EXTENDIDO)
    desde_a = ejecutar_comparativa(espacio, "A", "H", ["UCS"], 1)
    desde_b = ejecutar_comparativa(espacio, "B", "H", ["BFS"], 1)
    ok, motivos = comparables([*desde_a, *desde_b])
    assert not ok and any("inicios distintos" in m for m in motivos)


def test_comparables_con_resultados_a_mano_mira_los_extremos_de_la_ruta():
    ok, motivos = comparables(
        [resultado_busqueda("BFS", ["A", "B"], 1.0), resultado_busqueda("UCS", ["X", "B"], 1.0)]
    )
    assert not ok and any("inicios distintos" in m for m in motivos)
    ok, motivos = comparables(
        [resultado_busqueda("BFS", ["A", "B"], 1.0), resultado_busqueda("UCS", ["A", "C"], 1.0)]
    )
    assert not ok and any("objetivos distintos" in m for m in motivos)
    assert comparables([encontrado("BFS", 1.0), sin_ruta("UCS")]) == (True, [])  # sin ruta: no opina


def test_comparables_rechaza_mezclar_tiempo_medido_y_sin_medir():
    medido = resultado_busqueda("BFS", ["A", "B"], 1.0, tiempo_s=0.002)
    sin_medir = resultado_busqueda("UCS", ["A", "B"], 1.0)
    ok, motivos = comparables([medido, sin_medir])
    assert not ok and any("tiempo" in m for m in motivos)


def test_comparables_rechaza_un_algoritmo_repetido_y_la_lista_vacia():
    ok, motivos = comparables([encontrado("BFS", 1.0), encontrado("BFS", 1.0)])
    assert not ok and any("BFS" in m and "más de una vez" in m for m in motivos)
    assert comparables([]) == (False, ["No hay resultados que comparar."])


# ---------------------------------------------------------------------------
# registro_de_condiciones
# ---------------------------------------------------------------------------

def condiciones_de(problema, **kwargs):
    """``{nombre: Condicion}`` del registro de un problema."""
    registro = registro_de_condiciones(problema, **kwargs)
    assert all(isinstance(condicion, Condicion) for condicion in registro)
    nombres = [condicion.nombre for condicion in registro]
    assert len(nombres) == len(set(nombres))  # una condición por nombre
    return {condicion.nombre: condicion for condicion in registro}


def test_registro_de_condiciones_costo_unitario_asumido():
    sin_costos = cargar_ejemplo("grafo_lista.json").problema
    condiciones = condiciones_de(sin_costos, inicio="A", objetivo="H")
    assert "costo unitario asumido" in condiciones["Costos"].valor
    assert "cada arista cuesta 1" in condiciones["Costos"].valor
    con_costos = condiciones_de(cargar_ejemplo("grafo_costos.json").problema, inicio="A", objetivo="H")
    assert con_costos["Costos"].valor.startswith("los del archivo")
    assert "unitario" not in con_costos["Costos"].valor


def test_registro_de_condiciones_de_un_grafo():
    extendido = cargar_ejemplo(EXTENDIDO).problema
    condiciones = condiciones_de(extendido, inicio="A", objetivo="H")
    assert condiciones["Inicio"].valor == "A" and condiciones["Objetivo"].valor == "H"
    assert condiciones["Dirección"].valor == "no dirigido"
    assert "h(n) declarada para el objetivo H" in condiciones["Heurística"].valor
    assert [c.nombre for c in condiciones.values()][:2] == ["Inicio", "Objetivo"]
    # Lo que todos los algoritmos comparten y lo que solo usan algunos.
    assert all(
        condiciones[nombre].compartida
        for nombre in ("Inicio", "Objetivo", "Dirección", "Costos", "Repeticiones de tiempo",
                       "Medición de tiempo", "Medición de memoria")
    )
    assert not condiciones["Heurística"].compartida
    dirigido = condiciones_de(cargar_ejemplo("arbol_dirigido.json").problema)
    assert dirigido["Dirección"].valor == "dirigido"
    assert dirigido["Inicio"].valor == "sin elegir" and dirigido["Objetivo"].valor == "sin elegir"


def test_registro_de_condiciones_de_la_heuristica():
    extendido = cargar_ejemplo(EXTENDIDO).problema
    de_otro = condiciones_de(extendido, inicio="A", objetivo="G")["Heurística"].valor
    assert "otro objetivo" in de_otro and "H" in de_otro  # la del archivo es hacia H
    sin_h = condiciones_de(cargar_ejemplo("grafo_costos.json").problema, inicio="A", objetivo="H")
    assert "no hay h(n)" in sin_h["Heurística"].valor
    assert "Greedy y A*" in sin_h["Heurística"].valor


def test_registro_de_condiciones_de_un_laberinto():
    ocho = cargar_ejemplo("laberinto_8_movimientos.json").problema
    condiciones = condiciones_de(ocho, inicio=(0, 0), objetivo=(4, 4))
    assert condiciones["Inicio"].valor == "(0, 0)" and condiciones["Objetivo"].valor == "(4, 4)"
    assert "8" in condiciones["Movimientos"].valor and "diagonales" in condiciones["Movimientos"].valor
    assert condiciones["Costo del movimiento"].valor == "recto 1, diagonal 1.5"
    assert "Chebyshev" in condiciones["Heurística"].valor
    assert not condiciones["Heurística"].compartida
    cuatro = condiciones_de(cargar_ejemplo("laberinto_clase.json").problema, inicio=(0, 0), objetivo=(9, 11))
    assert cuatro["Movimientos"].valor.startswith("4")
    assert cuatro["Costo del movimiento"].valor == "1 por movimiento"
    assert "Manhattan" in cuatro["Heurística"].valor


def test_registro_de_condiciones_de_la_medicion():
    problema = cargar_ejemplo(EXTENDIDO).problema
    por_defecto = condiciones_de(problema)
    assert por_defecto["Repeticiones de tiempo"].valor == "hasta 20 corridas por algoritmo, con un límite de 2 s"
    propio = condiciones_de(problema, repeticiones=5, presupuesto_s=1.5)
    assert propio["Repeticiones de tiempo"].valor == "hasta 5 corridas por algoritmo, con un límite de 1.5 s"
    assert "mediana" in propio["Medición de tiempo"].valor
    assert "perf_counter" in propio["Medición de tiempo"].valor
    memoria = propio["Medición de memoria"].valor
    assert "tracemalloc" in memoria and "KiB" in memoria and "complementaria" in memoria


def test_registro_de_condiciones_de_una_optimizacion():
    problema = cargar_ejemplo("optimizacion_funcion.json").problema
    condiciones = condiciones_de(problema, semillas=[42, 43, 44])
    assert condiciones["Se busca"].valor == "maximizar"
    assert condiciones["Población"].valor == "60"
    assert condiciones["Generaciones"].valor == "120"
    assert condiciones["Prob. de cruce"].valor == "0.8"
    assert condiciones["Prob. de mutación"].valor == "0.1"
    assert condiciones["Elitismo"].valor == "2"
    assert condiciones["Semillas"].valor == "42, 43, 44"
    assert "x + y <= 4" in condiciones["Restricciones"].valor
    assert all(condicion.compartida for condicion in condiciones.values())
    # Sin semillas dadas, la del archivo.
    assert condiciones_de(problema)["Semillas"].valor == "42"
    # Los parámetros se leen del problema, no de valores fijos.
    distinto = dataclasses.replace(problema, parametros=ParametrosGA(poblacion=10, generaciones=5))
    assert condiciones_de(distinto)["Población"].valor == "10"
    # Una optimización no tiene tiempos por repetición ni heurística.
    assert "Heurística" not in condiciones and "Repeticiones de tiempo" not in condiciones


def test_registro_de_condiciones_de_un_paisaje():
    problema = cargar_ejemplo("optimizacion_paisaje.json").problema
    condiciones = condiciones_de(problema)
    assert condiciones["Se busca"].valor == "maximizar"
    assert "11 estados" in condiciones["Dominio"].valor
    assert condiciones["Semillas"].valor == str(problema.parametros.semilla)


def test_registro_de_condiciones_rechaza_lo_que_no_es_un_problema():
    with pytest.raises(TypeError, match="str"):
        registro_de_condiciones("no es un problema")


# ---------------------------------------------------------------------------
# conclusion_automatica
# ---------------------------------------------------------------------------

def llego(algoritmo, costo, pasos=2, expansiones=1):
    """Una búsqueda de ``I`` a ``F`` con ``pasos`` aristas: todas parten y llegan al mismo lugar."""
    ruta = ["I", *(f"M{i}" for i in range(pasos - 1)), "F"] if pasos else ["I"]
    return resultado_busqueda(algoritmo, ruta, costo, expansiones=expansiones)


POND = {"ponderado": True, "costos_no_negativos": True, "heuristica_admisible": None}
SIN_COSTOS = {"ponderado": False, "costos_no_negativos": True, "heuristica_admisible": None}


def concluir(resultados, criterio="costo", *, experimento=None, condiciones=(), hechos=None):
    return conclusion_automatica(
        resultados, criterio, experimento=experimento, condiciones=list(condiciones), hechos=hechos
    )


def test_conclusion_tiene_las_cinco_partes_en_orden(extendido):
    inferencia = inferencia_extendida()
    problema = cargar_ejemplo(EXTENDIDO).problema
    conclusion = conclusion_automatica(
        extendido,
        "costo",
        experimento=proponer_experimento(inferencia, "H"),
        condiciones=registro_de_condiciones(problema, inicio="A", objetivo="H"),
        hechos=inferencia.hechos,
    )
    assert [campo.name for campo in dataclasses.fields(ConclusionAutomatica)] == [
        "criterio", "resultados", "favorecido", "justificacion", "limitaciones"
    ]
    for campo in dataclasses.fields(ConclusionAutomatica):
        valor = getattr(conclusion, campo.name)
        assert isinstance(valor, str) and valor.strip(), campo.name
    texto = conclusion.como_texto()
    encabezados = ["Criterio:", "Resultados:", "Favorecido:", "Justificación:", "Limitaciones:"]
    posiciones = [texto.index(encabezado) for encabezado in encabezados]
    assert posiciones == sorted(posiciones) and len(set(posiciones)) == 5
    with pytest.raises(dataclasses.FrozenInstanceError):
        conclusion.criterio = "otro"


def test_conclusion_de_un_ganador_unico_por_costo():
    resultados = [llego("BFS", 14.0, pasos=2), llego("UCS", 9.0, pasos=3)]
    conclusion = concluir(resultados, "costo", hechos=POND)
    assert conclusion.favorecido == "UCS"
    assert "BFS: 14" in conclusion.resultados and "UCS: 9" in conclusion.resultados
    assert "UCS: ruta óptima demostrada en costo" in conclusion.justificacion
    assert "garantiza el menor costo" in conclusion.justificacion


def test_conclusion_reconoce_empate():
    resultados = [llego("BFS", 4.0, pasos=4), llego("UCS", 4.0, pasos=4)]
    conclusion = concluir(resultados, "costo", hechos=SIN_COSTOS)
    assert "sin ganador único" in conclusion.favorecido.lower()
    assert "BFS" in conclusion.favorecido and "UCS" in conclusion.favorecido
    # Con costo uniforme los dos están demostrados.
    assert "BFS: ruta óptima demostrada en costo" in conclusion.justificacion
    assert "UCS: ruta óptima demostrada en costo" in conclusion.justificacion


def test_empate_entre_ruta_demostrada_y_ruta_valida_los_distingue(extendido):
    # En grafo_extendido UCS, Greedy y A* llegan a 9, pero solo UCS lo garantiza.
    inferencia = inferencia_extendida()
    conclusion = concluir(extendido, "costo", hechos={**inferencia.hechos, "heuristica_admisible": None})
    assert "sin ganador único" in conclusion.favorecido.lower()
    for nombre in ("UCS", "Greedy", "A*"):
        assert nombre in conclusion.favorecido
    assert "UCS: ruta óptima demostrada en costo" in conclusion.justificacion
    assert "Greedy: ruta válida, sin garantía de ser óptima" in conclusion.justificacion
    assert "A*: ruta válida, sin garantía de ser óptima" in conclusion.justificacion
    assert "BFS" not in conclusion.favorecido  # costó 14


def test_a_estrella_con_h_inadmisible_no_se_declara_optimo():
    resultados = [llego("A*", 12.0), llego("Greedy", 15.0)]
    hechos = {**POND, "heuristica_admisible": False}
    conclusion = concluir(resultados, "costo", hechos=hechos)
    assert conclusion.favorecido == "A*"
    assert "óptima demostrada" not in conclusion.justificacion
    assert "A*: ruta válida, sin garantía de ser óptima" in conclusion.justificacion
    assert "no es admisible" in conclusion.justificacion
    # Sin verificar la admisibilidad, tampoco.
    sin_verificar = concluir(resultados, "costo", hechos=POND)
    assert "óptima demostrada" not in sin_verificar.justificacion
    assert "no se verificó" in sin_verificar.justificacion
    # Con h admisible sí está demostrada.
    admisible = concluir(resultados, "costo", hechos={**POND, "heuristica_admisible": True})
    assert "A*: ruta óptima demostrada en costo" in admisible.justificacion
    # Sin hechos (se ignora todo) A* nunca se da por óptimo.
    assert "óptima demostrada" not in concluir(resultados, "costo").justificacion


def test_una_garantia_que_otro_resultado_contradice_se_dice():
    resultados = [llego("UCS", 9.0), llego("A*", 12.0)]
    conclusion = concluir(resultados, "costo", hechos={**POND, "heuristica_admisible": True})
    assert conclusion.favorecido == "UCS"
    assert "contradice" in conclusion.limitaciones
    assert "A*" in conclusion.limitaciones


def test_con_costos_negativos_ucs_no_se_declara_optimo():
    resultados = [llego("UCS", 3.0), llego("BFS", 5.0)]
    conclusion = concluir(resultados, "costo", hechos={**POND, "costos_no_negativos": False})
    assert conclusion.favorecido == "UCS"
    assert "óptima demostrada" not in conclusion.justificacion
    assert "costos negativos" in conclusion.justificacion


def test_no_confunde_menos_pasos_con_menor_costo():
    resultados = [llego("BFS", 14.0, pasos=2), llego("UCS", 9.0, pasos=3)]
    por_pasos = concluir(resultados, "pasos", hechos=POND)
    assert por_pasos.favorecido == "BFS"
    assert "BFS: ruta óptima demostrada en pasos" in por_pasos.justificacion
    textos = por_pasos.justificacion + por_pasos.limitaciones
    assert "óptima demostrada en costo" not in textos
    # El favorecido por pasos no es el de menor costo, y la conclusión lo advierte.
    assert "menos pasos no es menor costo" in por_pasos.limitaciones.lower()
    assert "14" in por_pasos.limitaciones and "9" in por_pasos.limitaciones
    assert "UCS" in por_pasos.limitaciones
    por_costo = concluir(resultados, "costo", hechos=POND)
    assert por_costo.favorecido == "UCS"
    # Con costos distintos BFS no minimiza el costo: ni siquiera cuando sale el más barato.
    barato = concluir([llego("BFS", 9.0, pasos=2), llego("DFS", 14.0, pasos=4)], "costo", hechos=POND)
    assert barato.favorecido == "BFS" and "óptima demostrada" not in barato.justificacion
    assert "BFS: ruta válida, sin garantía de ser óptima" in barato.justificacion
    assert "minimiza pasos, no costo" in barato.justificacion


def test_dfs_y_greedy_nunca_se_dan_por_optimos():
    for nombre in ("DFS", "Greedy"):
        for criterio in ("costo", "pasos"):
            conclusion = concluir([llego(nombre, 1.0, pasos=1)], criterio, hechos=SIN_COSTOS)
            assert "óptima demostrada" not in conclusion.justificacion, (nombre, criterio)
            assert f"{nombre}: ruta válida, sin garantía" in conclusion.justificacion


def test_con_costo_uniforme_ucs_y_a_estrella_tambien_minimizan_pasos():
    resultados = [llego("UCS", 3.0, pasos=3), llego("DFS", 5.0, pasos=5)]
    uniforme = concluir(resultados, "pasos", hechos=SIN_COSTOS)
    assert uniforme.favorecido == "UCS"
    assert "UCS: ruta óptima demostrada en pasos" in uniforme.justificacion
    ponderado = concluir(resultados, "pasos", hechos=POND)
    assert ponderado.favorecido == "UCS"
    assert "UCS: ruta válida, sin garantía de ser óptima" in ponderado.justificacion


def test_conclusion_por_expansiones_mide_esfuerzo_no_calidad():
    resultados = [llego("BFS", 14.0, expansiones=8), llego("Greedy", 9.0, expansiones=4)]
    conclusion = concluir(resultados, "expansiones", hechos=POND)
    assert conclusion.favorecido == "Greedy"
    assert "BFS: 8" in conclusion.resultados and "Greedy: 4" in conclusion.resultados
    assert "no mide la calidad de la ruta" in conclusion.justificacion
    assert "Greedy: ruta válida, sin garantía de ser óptima" in conclusion.justificacion


def test_conclusion_por_tiempo():
    def con_tiempo(nombre, segundos):
        return resultado_busqueda(nombre, ["A", "B"], 1.0, tiempo_s=segundos)

    claro = concluir([con_tiempo("BFS", 0.003), con_tiempo("DFS", 0.001)], "tiempo", hechos=POND)
    assert claro.favorecido == "DFS"
    assert "BFS: 3 ms" in claro.resultados and "DFS: 1 ms" in claro.resultados
    assert "mediana" in claro.limitaciones
    # Una diferencia de menos del 5 % es ruido de la medición: empate.
    ruido = concluir([con_tiempo("BFS", 0.00100), con_tiempo("DFS", 0.00103)], "tiempo", hechos=POND)
    assert "sin ganador único" in ruido.favorecido.lower()
    # Lo que no se midió no compite, y se dice.
    sin_medir = concluir(
        [con_tiempo("BFS", 0.002), resultado_busqueda("DFS", ["A", "B"], 1.0)], "tiempo", hechos=POND
    )
    assert sin_medir.favorecido == "BFS"
    assert "DFS" in sin_medir.limitaciones and "sin tiempo medido" in sin_medir.limitaciones
    # Quien no encontró ruta no gana por rápido.
    rapido = resultado_busqueda("UCS", None, None, tiempo_s=0.0001)
    assert concluir([con_tiempo("BFS", 0.002), rapido], "tiempo", hechos=POND).favorecido == "BFS"


def test_un_solo_algoritmo_con_ruta_es_el_favorecido_por_ser_el_unico():
    conclusion = concluir([llego("BFS", 4.0), sin_ruta("UCS")], "costo", hechos=POND)
    assert conclusion.favorecido == "BFS"
    assert "único que encontró ruta" in conclusion.justificacion
    assert "UCS no encontró ruta" in conclusion.resultados


def test_un_solo_resultado_no_se_compara_con_nadie():
    conclusion = concluir([llego("BFS", 4.0)], "costo", hechos=POND)
    assert conclusion.favorecido.startswith("Sin comparación")
    assert "BFS" in conclusion.favorecido


def test_si_nadie_encontro_ruta_no_hay_favorecido():
    agotaron = concluir([sin_ruta("BFS"), sin_ruta("UCS")], "costo", hechos=POND)
    assert agotaron.favorecido.startswith("Ninguno")
    assert "no existe ruta" in agotaron.justificacion
    sin_agotar = concluir([sin_ruta("BFS", notas=()), sin_ruta("UCS", notas=())], "costo", hechos=POND)
    assert sin_agotar.favorecido.startswith("Ninguno")
    assert "no existe ruta" not in sin_agotar.justificacion
    assert "no prueba" in sin_agotar.justificacion
    for conclusion in (agotaron, sin_agotar):
        assert all(getattr(conclusion, c.name).strip() for c in dataclasses.fields(conclusion))


def test_resultados_no_comparables_no_dan_favorecido():
    resultados = [
        resultado_busqueda("BFS", ["A", "B"], 1.0),
        resultado_busqueda("UCS", ["X", "B"], 1.0),
    ]
    conclusion = concluir(resultados, "costo", hechos=POND)
    assert conclusion.favorecido.startswith("Ninguno")
    assert "inicios distintos" in conclusion.justificacion
    assert all(getattr(conclusion, c.name).strip() for c in dataclasses.fields(conclusion))


def test_un_criterio_desconocido_lanza():
    with pytest.raises(ValueError, match="criterio") as error:
        concluir([llego("BFS", 1.0)], "belleza")
    assert "pasos, costo, expansiones, tiempo" in str(error.value)


def test_la_conclusion_dice_que_experimento_se_cumplio_y_que_falto():
    inferencia = inferencia_extendida()
    experimento = proponer_experimento(inferencia, "H")  # E3: A* contra UCS y Greedy
    assert experimento.id == "E3"
    # Con los tres algoritmos del experimento, A* queda entre los favorecidos por costo.
    resultados = ejecutar_comparativa(
        espacio_de_ejemplo(EXTENDIDO), "A", "H", ["UCS", "Greedy", "A*"], 3
    )
    completo = concluir(resultados, "costo", experimento=experimento, hechos=inferencia.hechos)
    assert "E3" in completo.limitaciones
    assert "A* quedó entre los favorecidos" in completo.limitaciones
    assert "faltan" not in completo.limitaciones
    # Si el principal no gana, también se dice.
    por_expansiones = concluir(
        [llego("A*", 9.0, expansiones=6), llego("UCS", 9.0, expansiones=8),
         llego("Greedy", 12.0, expansiones=3)],
        "expansiones", experimento=experimento, hechos=inferencia.hechos,
    )
    assert "A* no quedó entre los favorecidos" in por_expansiones.limitaciones
    # Con menos algoritmos de los que pedía el experimento, se avisa cuáles faltan.
    parcial = concluir(
        [llego("BFS", 14.0), llego("DFS", 14.0)], "costo", experimento=experimento, hechos=POND
    )
    assert "faltan A*, UCS y Greedy" in parcial.limitaciones


def test_la_conclusion_nombra_las_condiciones_que_no_son_de_todos():
    condiciones = [
        Condicion("Inicio", "A", True),
        Condicion("Heurística", "h(n) declarada para el objetivo H", False),
    ]
    conclusion = concluir([llego("BFS", 4.0), llego("UCS", 4.0)], condiciones=condiciones, hechos=POND)
    assert "no son iguales para todos" in conclusion.limitaciones
    assert "Heurística: h(n) declarada para el objetivo H" in conclusion.limitaciones
    assert "Inicio" not in conclusion.limitaciones  # la compartida no es una limitación
    sin_distintas = concluir([llego("BFS", 4.0), llego("UCS", 4.0)], condiciones=condiciones[:1], hechos=POND)
    assert "no son iguales para todos" not in sin_distintas.limitaciones
    # Siempre queda dicho que es una sola instancia.
    assert "una sola instancia" in sin_distintas.limitaciones


def test_la_conclusion_es_determinista_y_no_modifica_sus_entradas(extendido):
    inferencia = inferencia_extendida()
    copia = copy.deepcopy(extendido)
    hechos = dict(inferencia.hechos)
    condiciones = registro_de_condiciones(cargar_ejemplo(EXTENDIDO).problema, inicio="A", objetivo="H")
    primera = concluir(extendido, "costo", hechos=inferencia.hechos, condiciones=condiciones)
    segunda = concluir(extendido, "costo", hechos=inferencia.hechos, condiciones=condiciones)
    assert primera == segunda
    assert extendido == copia and inferencia.hechos == hechos


@pytest.mark.parametrize("criterio", ["pasos", "costo", "expansiones", "tiempo"])
@pytest.mark.parametrize("ejemplo", EJEMPLOS_DE_BUSQUEDA)
def test_cada_ejemplo_tiene_su_conclusion(ejemplo, criterio):
    problema, objetivo, resultados = comparativa_del_ejemplo(ejemplo)
    inferencia = inferir(analizar(problema, objetivo), "menor_costo", "garantia")
    inicio, _ = extremos_validos(problema)
    conclusion = conclusion_automatica(
        resultados,
        criterio,
        experimento=proponer_experimento(inferencia, str(objetivo)),
        condiciones=registro_de_condiciones(problema, inicio=inicio, objetivo=objetivo),
        hechos=inferencia.hechos,
    )
    assert comparables(resultados) == (True, [])
    for campo in dataclasses.fields(conclusion):
        valor = getattr(conclusion, campo.name)
        assert valor.strip() and not re.search(r"\b(None|nan|inf)\b", valor, re.IGNORECASE), (campo.name, valor)


def test_la_limitacion_agrupa_las_rutas_que_cuestan_mas_o_tienen_mas_pasos():
    por_pasos = concluir(
        [llego("BFS", 14.0, pasos=2), llego("DFS", 14.0, pasos=2), llego("UCS", 9.0, pasos=3)],
        "pasos", hechos=POND,
    )
    assert "la ruta de BFS (14) y DFS (14) cuestan más que la de UCS (9)" in por_pasos.limitaciones
    por_costo = concluir([llego("UCS", 9.0, pasos=3), llego("BFS", 14.0, pasos=2)], "costo", hechos=POND)
    assert "Menor costo no es menos pasos" in por_costo.limitaciones
    assert "la ruta de UCS (3) tiene más pasos que la de BFS (2)" in por_costo.limitaciones
    # Si el favorecido ya es el de menos pasos y el de menor costo, no hay nada que advertir.
    parejo = concluir([llego("UCS", 9.0, pasos=2), llego("BFS", 14.0, pasos=2)], "costo", hechos=POND)
    assert "no es" not in parejo.limitaciones.split("Es una sola instancia")[0]


@pytest.mark.parametrize(
    "segundos, esperado",
    [(0.000013617, "0.0136 ms"), (0.0025, "2.5 ms"), (1.2346, "1235 ms"), (0.003, "3 ms")],
)
def test_el_tiempo_se_escribe_con_tres_cifras(segundos, esperado):
    medido = resultado_busqueda("BFS", ["A", "B"], 1.0, tiempo_s=segundos)
    otro = resultado_busqueda("DFS", ["A", "B"], 1.0, tiempo_s=segundos * 10)
    conclusion = concluir([medido, otro], "tiempo", hechos=POND)
    assert f"BFS: {esperado}" in conclusion.resultados
