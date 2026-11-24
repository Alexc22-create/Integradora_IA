"""Pruebas de las estructuras de resultado y de la tabla de iteraciones."""
import math

import pytest

from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import (
    COLUMNAS_POR_ALGORITMO,
    MAX_PASOS_REGISTRADOS,
    NOTA_SIN_RUTA,
    PREFIJO_ENTRADA_IGNORADA,
    PREFIJO_TOPE_DE_PASOS,
    HeuristicaConsultada,
    Paso,
    RegistroDePasos,
    ResultadoBusqueda,
    costo_de_ruta,
    describir_estado,
    formatear_numero,
    pasos_a_dataframe,
    problemas_de_entrada,
    condicion_de_terminacion,
    reconstruir_ruta,
    resultado_entrada_invalida,
    resultado_final,
)
from integradora.datos.cargador import cargar_ejemplo
from tests.utiles import (
    PREFIJO_SIN_H,
    con_tope,
    espacio_de_ejemplo,
    espacio_grafo,
    espacio_grafo_con_costos,
    espacio_grafo_con_heuristica,
    espacio_laberinto,
    nota_objetivo_sin_h,
)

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


def _espacio(ejemplo: str):
    return crear_espacio(cargar_ejemplo(ejemplo).problema)


def _paso(iteracion: int = 1, actual="A", **campos) -> Paso:
    base = dict(
        iteracion=iteracion,
        actual=actual,
        frontera_antes=[],
        vecinos=[],
        agregados=[],
        frontera_despues=[],
        visitados=[],
    )
    base.update(campos)
    return Paso(**base)


def _registro(pasos=(), registrar=True) -> RegistroDePasos:
    """Un registro de pasos que ya guarda ``pasos`` (sin pasar por el tope)."""
    registro = RegistroDePasos(registrar)
    registro.pasos.extend(pasos)
    return registro


def _resultado(pasos, algoritmo="BFS") -> ResultadoBusqueda:
    return ResultadoBusqueda(
        algoritmo=algoritmo,
        encontrada=False,
        ruta=None,
        costo=None,
        orden_expansion=[],
        pasos=pasos,
        expansiones=len(pasos),
        generados=0,
    )


def test_costo_de_ruta():
    esp = _espacio("grafo_costos.json")
    assert costo_de_ruta(esp, ["A", "C", "F", "H"]) == 9.0
    with pytest.raises(ValueError):
        costo_de_ruta(esp, ["A", "H"])


def test_costo_de_ruta_de_un_solo_nodo_o_vacia_es_cero():
    esp = _espacio("grafo_costos.json")
    assert costo_de_ruta(esp, ["A"]) == 0.0
    assert costo_de_ruta(esp, []) == 0.0


def test_costo_de_ruta_en_laberinto_cuenta_un_paso_por_movimiento():
    esp = _espacio("laberinto_notas.json")
    assert costo_de_ruta(esp, [(0, 0), (0, 1), (1, 1)]) == 2.0


def test_costo_de_ruta_con_arista_faltante_nombra_los_nodos():
    esp = _espacio("laberinto_notas.json")
    with pytest.raises(ValueError, match=r"\(0, 0\).*\(3, 3\)"):
        costo_de_ruta(esp, [(0, 0), (3, 3)])
    esp = _espacio("grafo_costos.json")
    with pytest.raises(ValueError, match="A.*H"):
        costo_de_ruta(esp, ["A", "H"])


def test_costo_de_ruta_devuelve_float():
    esp = _espacio("grafo_lista.json")
    costo = costo_de_ruta(esp, ["A", "B", "E", "H"])
    assert costo == 3.0
    assert isinstance(costo, float)


def test_truncado():
    esp = _espacio("grafo_lista.json")
    df, truncado = pasos_a_dataframe(
        _resultado([_paso(i) for i in range(1, 601)]), esp
    )
    assert len(df) == 500
    assert truncado is True
    df, truncado = pasos_a_dataframe(_resultado([_paso(i) for i in range(1, 11)]), esp)
    assert len(df) == 10
    assert truncado is False


def test_truncado_conserva_las_primeras_filas_y_respeta_el_limite_exacto():
    esp = _espacio("grafo_lista.json")
    res = _resultado([_paso(i) for i in range(1, 601)])
    df, truncado = pasos_a_dataframe(res, esp, max_filas=5)
    assert list(df["Paso"]) == [1, 2, 3, 4, 5]
    assert truncado is True
    # Con exactamente max_filas pasos no hay nada que recortar.
    df, truncado = pasos_a_dataframe(_resultado([_paso(i) for i in range(1, 6)]), esp, 5)
    assert len(df) == 5
    assert truncado is False


def test_max_filas_negativo_es_un_error():
    with pytest.raises(ValueError, match="max_filas"):
        pasos_a_dataframe(_resultado([_paso()]), _espacio("grafo_lista.json"), -1)


def test_columnas_de_bfs():
    assert COLUMNAS_POR_ALGORITMO["BFS"] == COLUMNAS_BFS
    df, _ = pasos_a_dataframe(_resultado([_paso()]), _espacio("grafo_lista.json"))
    assert list(df.columns) == COLUMNAS_BFS


def test_dfs_tiene_las_mismas_columnas_que_bfs():
    assert COLUMNAS_POR_ALGORITMO["DFS"] == COLUMNAS_BFS
    # Cada algoritmo tiene su propia lista: cambiar la de uno no cambia la del otro.
    assert COLUMNAS_POR_ALGORITMO["DFS"] is not COLUMNAS_POR_ALGORITMO["BFS"]


def test_formato_de_la_tabla_en_grafo():
    esp = _espacio("grafo_lista.json")
    paso = Paso(
        iteracion=1,
        actual="A",
        frontera_antes=["A"],
        vecinos=["B", "C"],
        agregados=["B", "C"],
        frontera_despues=["B", "C"],
        visitados=["A", "B", "C"],
    )
    df, truncado = pasos_a_dataframe(_resultado([paso]), esp)
    fila = df.iloc[0]
    assert truncado is False
    assert fila["Paso"] == 1
    assert fila["Frontera antes"] == "[A]"
    assert fila["Nodo extraído"] == "A"
    assert fila["Vecinos"] == "[B, C]"
    assert fila["Agregados"] == "[B, C]"
    assert fila["Frontera después"] == "[B, C]"
    assert fila["Visitados"] == "[A, B, C]"


def test_lista_vacia_se_muestra_como_corchetes():
    df, _ = pasos_a_dataframe(_resultado([_paso()]), _espacio("grafo_lista.json"))
    assert df.iloc[0]["Agregados"] == "[]"
    assert df.iloc[0]["Frontera después"] == "[]"


def test_formato_de_la_tabla_en_laberinto():
    esp = _espacio("laberinto_notas.json")
    paso = _paso(
        2,
        actual=(0, 1),
        frontera_antes=[(0, 1)],
        vecinos=[(0, 0), (1, 1)],
        agregados=[(1, 1)],
        frontera_despues=[(1, 1)],
        visitados=[(0, 0), (0, 1), (1, 1)],
    )
    df, _ = pasos_a_dataframe(_resultado([paso]), esp)
    fila = df.iloc[0]
    assert fila["Nodo extraído"] == "(0, 1)"
    assert fila["Frontera antes"] == "[(0, 1)]"
    assert fila["Vecinos"] == "[(0, 0), (1, 1)]"
    assert fila["Visitados"] == "[(0, 0), (0, 1), (1, 1)]"


def test_nombres_numericos_con_espacios_o_enie_llegan_intactos_a_la_tabla():
    from integradora.datos.modelos import ProblemaGrafo

    problema = ProblemaGrafo(
        adyacencia={"1": {"Nodo ñ": 1.0}, "Nodo ñ": {"1": 1.0}},
        dirigido=False,
        ponderado=False,
        tipo="grafo",
    )
    esp = crear_espacio(problema)
    paso = _paso(
        1,
        actual="1",
        frontera_antes=["1"],
        vecinos=["Nodo ñ"],
        agregados=["Nodo ñ"],
        frontera_despues=["Nodo ñ"],
        visitados=["1", "Nodo ñ"],
    )
    df, _ = pasos_a_dataframe(_resultado([paso]), esp)
    fila = df.iloc[0]
    assert fila["Nodo extraído"] == "1"
    assert fila["Agregados"] == "[Nodo ñ]"
    assert fila["Visitados"] == "[1, Nodo ñ]"


def test_sin_pasos_da_tabla_vacia_con_sus_columnas():
    df, truncado = pasos_a_dataframe(_resultado([]), _espacio("grafo_lista.json"))
    assert len(df) == 0
    assert list(df.columns) == COLUMNAS_BFS
    assert truncado is False


def test_algoritmo_desconocido_lanza_value_error_en_espanol():
    res = _resultado([_paso()], algoritmo="Inexistente")
    with pytest.raises(ValueError, match="Inexistente"):
        pasos_a_dataframe(res, _espacio("grafo_lista.json"))


def test_columnas_pueden_nombrar_claves_de_extra(monkeypatch):
    monkeypatch.setitem(
        COLUMNAS_POR_ALGORITMO,
        "FALSO",
        ["Paso", "Nodo extraído", "g", "Cola (g, nodo)", "h"],
    )
    esp = _espacio("grafo_lista.json")
    pasos = [
        _paso(1, "A", extra={"g": 0.0, "Cola (g, nodo)": [(0.0, "A")], "h": 8.0}),
        _paso(2, "B", extra={"g": 2.0, "Cola (g, nodo)": [(2.0, "B"), (5.0, "C")]}),
    ]
    df, _ = pasos_a_dataframe(_resultado(pasos, algoritmo="FALSO"), esp)
    assert list(df.columns) == ["Paso", "Nodo extraído", "g", "Cola (g, nodo)", "h"]
    # Los números de extra se conservan tal cual; las listas se formatean, y los
    # números que van dentro de ellas se muestran sin decimales sobrantes.
    assert list(df["g"]) == [0.0, 2.0]
    assert df.iloc[0]["Cola (g, nodo)"] == "[(0, A)]"
    assert df.iloc[1]["Cola (g, nodo)"] == "[(2, B), (5, C)]"
    assert df.iloc[0]["h"] == 8.0
    # Un paso sin esa clave deja la celda vacía en lugar de fallar.
    assert df["h"].isna().iloc[1]


def test_extra_con_estados_de_laberinto_usa_su_nombre(monkeypatch):
    monkeypatch.setitem(COLUMNAS_POR_ALGORITMO, "FALSO", ["Nodo extraído", "Cola (g, nodo)"])
    esp = _espacio("laberinto_notas.json")
    paso = _paso(1, (0, 0), extra={"Cola (g, nodo)": [(1.0, (0, 1))]})
    df, _ = pasos_a_dataframe(_resultado([paso], algoritmo="FALSO"), esp)
    assert df.iloc[0]["Cola (g, nodo)"] == "[(1, (0, 1))]"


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


def test_columnas_de_ucs():
    assert COLUMNAS_POR_ALGORITMO["UCS"] == COLUMNAS_UCS
    df, _ = pasos_a_dataframe(_resultado([_paso()], algoritmo="UCS"), _espacio("grafo_costos.json"))
    assert list(df.columns) == COLUMNAS_UCS


def test_ucs_lee_la_frontera_de_frontera_antes_y_los_mejores_costos_de_mejor_costo():
    paso = _paso(
        0,
        "A",
        frontera_antes=[(0.0, "A"), (2.5, "B")],
        extra={
            "g": 0.0,
            "mejor_costo": {"A": 0.0, "B": 2.5},
            "Vecinos con nuevo costo": {"B": 2.5, "C": 5.0},
            "Actualización de costos y padres": "B: 2.5 (padre A), C: 5 (padre A)",
        },
    )
    df, _ = pasos_a_dataframe(_resultado([paso], algoritmo="UCS"), _espacio("grafo_costos.json"))
    fila = df.iloc[0]
    assert fila["Frontera (g, nodo)"] == "[(0, A), (2.5, B)]"
    assert fila["g"] == 0.0
    assert fila["Vecinos con nuevo costo"] == "B: 2.5, C: 5"
    assert fila["Actualización de costos y padres"] == "B: 2.5 (padre A), C: 5 (padre A)"
    # El alias lee ``extra["mejor_costo"]``; no hay una segunda copia bajo el nombre de la columna.
    assert fila["Mejores costos"] == "A: 0, B: 2.5"
    for columna in COLUMNAS_UCS:
        assert df[columna].notna().any(), columna


def test_las_columnas_de_ucs_sin_sus_claves_quedan_vacias_sin_fallar():
    df, _ = pasos_a_dataframe(_resultado([_paso()], algoritmo="UCS"), _espacio("grafo_costos.json"))
    assert df["Mejores costos"].isna().all()
    assert df["Frontera (g, nodo)"].iloc[0] == "[]"


def test_un_diccionario_en_una_celda_se_muestra_como_clave_valor_en_su_orden():
    esp = _espacio("laberinto_notas.json")
    paso = _paso(0, (0, 0), extra={"mejor_costo": {(0, 0): 0.0, (0, 1): 1.0, (1, 1): 2.5}})
    df, _ = pasos_a_dataframe(_resultado([paso], algoritmo="UCS"), esp)
    assert df.iloc[0]["Mejores costos"] == "(0, 0): 0, (0, 1): 1, (1, 1): 2.5"

    esp = _espacio("grafo_costos.json")
    for diccionario, texto in [
        ({"B": 2.0, "A": 0.0}, "B: 2, A: 0"),  # el orden de inserción, no el alfabético
        ({}, ""),
        ({"A": 1234.5}, "A: 1234.5"),
    ]:
        paso = _paso(0, "A", extra={"mejor_costo": diccionario})
        df, _ = pasos_a_dataframe(_resultado([paso], algoritmo="UCS"), esp)
        assert df.iloc[0]["Mejores costos"] == texto


def test_los_numeros_dentro_de_listas_tuplas_y_diccionarios_se_muestran_con_g():
    esp = _espacio("grafo_costos.json")
    paso = _paso(
        0,
        "A",
        frontera_antes=[(2.0, "B"), (9.0, "C"), (0.5, "D")],
        extra={"g": 9.0, "mejor_costo": {"A": 0.0, "B": 9.0, "C": 0.1 + 0.2}},
    )
    df, _ = pasos_a_dataframe(_resultado([paso], algoritmo="UCS"), esp)
    fila = df.iloc[0]
    assert fila["Frontera (g, nodo)"] == "[(2, B), (9, C), (0.5, D)]"
    assert fila["Mejores costos"] == "A: 0, B: 9, C: 0.3"
    # Un número suelto no se convierte en texto: la columna sigue siendo numérica.
    assert fila["g"] == 9.0 and isinstance(fila["g"], float)


def test_las_tablas_de_ucs_se_serializan_con_arrow():
    import pyarrow as pa

    esp = _espacio("grafo_costos.json")
    pasos = [
        _paso(
            i,
            "A",
            frontera_antes=[(float(i), "A")],
            extra={
                "g": float(i),
                "mejor_costo": {"A": 0.0},
                "Actualización de costos y padres": "",
                "Vecinos con nuevo costo": {},
            },
        )
        for i in range(3)
    ]
    df, _ = pasos_a_dataframe(_resultado(pasos, algoritmo="UCS"), esp)
    pa.Table.from_pandas(df)  # no debe lanzar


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


def test_columnas_de_greedy():
    # Las de BFS con "Nodo expandido" y la h del nodo justo después de su padre.
    assert COLUMNAS_POR_ALGORITMO["Greedy"] == COLUMNAS_GREEDY
    assert COLUMNAS_GREEDY == (
        COLUMNAS_BFS[:2] + ["Nodo expandido", "Padre", "h"] + COLUMNAS_BFS[4:]
    )
    df, _ = pasos_a_dataframe(
        _resultado([_paso()], algoritmo="Greedy"), _espacio("grafo_extendido.json")
    )
    assert list(df.columns) == COLUMNAS_GREEDY


def test_greedy_lee_h_de_extra_y_las_fronteras_como_pares_h_nodo():
    paso = _paso(
        0,
        "A",
        frontera_antes=[(8.0, "A")],
        frontera_despues=[(4.0, "C"), (10.0, "B")],
        extra={"h": 8.0},
    )
    df, _ = pasos_a_dataframe(
        _resultado([paso], algoritmo="Greedy"), _espacio("grafo_extendido.json")
    )
    fila = df.iloc[0]
    assert fila["h"] == 8.0 and isinstance(fila["h"], float)
    assert fila["Frontera antes"] == "[(8, A)]"
    assert fila["Frontera después"] == "[(4, C), (10, B)]"
    assert df["h"].dtype == float


def test_formatear_numero_de_valores_finitos_no_cambia():
    assert formatear_numero(9.0) == "9"
    assert formatear_numero(2.5) == "2.5"
    assert formatear_numero(0.0) == "0"
    assert formatear_numero(-3.5) == "-3.5"
    assert formatear_numero(7) == "7"
    assert formatear_numero(0.1 + 0.2) == "0.3"
    assert formatear_numero(1e20) == "1e+20"
    assert formatear_numero(1234.5) == "1234.5"
    assert formatear_numero(1e-7) == "1e-07"


def test_formatear_numero_escribe_el_infinito_con_su_simbolo():
    assert formatear_numero(math.inf) == "∞"
    assert formatear_numero(-math.inf) == "-∞"
    assert formatear_numero(float("inf")) == "∞"
    # Lo que no es un infinito se queda como estaba: el NaN sigue siendo "nan".
    assert formatear_numero(math.nan) == "nan"


def test_los_infinitos_dentro_de_listas_tuplas_y_diccionarios_se_muestran_con_su_simbolo():
    esp = _espacio("grafo_extendido.json")
    paso = _paso(
        0,
        "A",
        frontera_antes=[(math.inf, "B"), (2.0, "C")],
        extra={"h": math.inf, "mejor_costo": {"A": -math.inf}},
    )
    df, _ = pasos_a_dataframe(_resultado([paso], algoritmo="UCS"), esp)
    assert df.iloc[0]["Frontera (g, nodo)"] == "[(∞, B), (2, C)]"
    assert df.iloc[0]["Mejores costos"] == "A: -∞"


def test_una_columna_con_un_infinito_pasa_entera_a_texto_y_se_serializa_con_arrow():
    import pyarrow as pa

    esp = _espacio("grafo_extendido.json")
    pasos = [
        _paso(0, "A", extra={"h": 8.0}),
        _paso(1, "B", extra={"h": math.inf}),
        _paso(2, "H", extra={"h": 0.5}),
    ]
    df, _ = pasos_a_dataframe(_resultado(pasos, algoritmo="Greedy"), esp)
    # Con floats y textos mezclados en una columna Arrow falla: se escribe toda como texto.
    assert df["h"].tolist() == ["8", "∞", "0.5"]
    pa.Table.from_pandas(df)  # no debe lanzar

    # Sin infinitos la columna sigue siendo numérica; las demás columnas no se tocan.
    df, _ = pasos_a_dataframe(_resultado(pasos[::2], algoritmo="Greedy"), esp)
    assert df["h"].tolist() == [8.0, 0.5] and df["h"].dtype == float
    assert df["Paso"].dtype == int


def test_solo_la_columna_con_un_infinito_pasa_a_texto():
    esp = _espacio("grafo_extendido.json")
    pasos = [_paso(0, "A", extra={"h": math.inf}), _paso(1, "B", extra={"h": 2.0})]
    df, _ = pasos_a_dataframe(_resultado(pasos, algoritmo="Greedy"), esp)
    assert df["h"].tolist() == ["∞", "2"]
    assert df["Paso"].tolist() == [0, 1] and df["Paso"].dtype == int


def test_valores_por_defecto_de_los_dataclasses():
    paso = _paso()
    assert paso.extra == {}
    otro = _paso()
    paso.extra["g"] = 1.0
    assert otro.extra == {}  # cada instancia tiene su propio diccionario

    res = _resultado([])
    assert res.tiempo_s is None
    assert res.notas == []
    res.notas.append("nota")
    assert _resultado([]).notas == []


# --- h de Greedy y A*: nodos sin h declarada ---


def test_la_heuristica_consultada_da_la_h_declarada_y_pregunta_una_vez_por_nodo():
    esp = espacio_grafo_con_heuristica({"A": ["Z"], "Z": []}, "Z", {"A": 3, "Z": 0})
    preguntas = []
    original = esp.heuristica
    esp.heuristica = lambda estado, objetivo: preguntas.append(estado) or original(estado, objetivo)
    h = HeuristicaConsultada(esp, "Z")
    assert [h("A"), h("Z"), h("A"), h("A")] == [3.0, 0.0, 3.0, 3.0]
    assert preguntas == ["A", "Z"]
    assert all(isinstance(valor, float) for valor in (h("A"), h("Z")))
    assert h.notas() == []


def test_un_nodo_sin_h_vale_infinito_y_su_nota_lista_los_nombres_en_orden_de_consulta():
    esp = espacio_grafo_con_heuristica({"A": [], "Q": [], "B": [], "Z": []}, "Z", {"Z": 0})
    h = HeuristicaConsultada(esp, "Z")
    assert [h("A"), h("Q"), h("B"), h("Q")] == [math.inf] * 4
    assert h.notas() == [PREFIJO_SIN_H + "A, Q, B"]  # cada nombre una vez


def test_la_nota_de_nodos_sin_h_esta_acotada_a_cinco_nombres():
    nodos = [f"N{i}" for i in range(8)]
    esp = espacio_grafo_con_heuristica({n: [] for n in nodos}, "N7", {"N7": 0})
    h = HeuristicaConsultada(esp, "N7")
    for nodo in nodos[:6]:
        h(nodo)
    assert h.notas() == [PREFIJO_SIN_H + "N0, N1, N2, N3, N4 y 1 más"]
    h(nodos[6])
    assert h.notas() == [PREFIJO_SIN_H + "N0, N1, N2, N3, N4 y 2 más"]


def test_el_objetivo_sin_h_vale_cero_con_su_propia_nota_y_no_cuenta_entre_los_sin_h():
    esp = espacio_grafo_con_heuristica({"A": [], "Q": [], "Z": []}, "Z", {})
    h = HeuristicaConsultada(esp, "Z")
    assert [h("A"), h("Z"), h("Q"), h("Z")] == [math.inf, 0.0, math.inf, 0.0]
    assert isinstance(h("Z"), float)
    # La del objetivo va primero y una sola vez; el objetivo no entra en la lista de nodos sin h.
    assert h.notas() == [nota_objetivo_sin_h("Z"), PREFIJO_SIN_H + "A, Q"]
    # Pedir las notas no cambia nada: se pueden pedir más de una vez.
    assert h.notas() == h.notas()


def test_el_objetivo_sin_h_sin_otros_nodos_sin_h_solo_lleva_su_nota():
    esp = espacio_grafo_con_heuristica({"A": ["Z"], "Z": []}, "Z", {"A": 3})
    h = HeuristicaConsultada(esp, "Z")
    assert (h("A"), h("Z")) == (3.0, 0.0)
    assert h.notas() == [nota_objetivo_sin_h("Z")]


def test_el_objetivo_con_h_declarada_conserva_su_valor_y_no_lleva_nota():
    esp = espacio_grafo_con_heuristica({"A": [], "Z": []}, "Z", {"A": 1, "Z": 4})
    h = HeuristicaConsultada(esp, "Z")
    assert (h("A"), h("Z")) == (1.0, 4.0)  # un 4 declarado es un dato del usuario: no se toca
    assert h.notas() == []


def test_un_objetivo_que_nunca_se_consulta_no_deja_nota_aunque_no_tenga_h():
    esp = espacio_grafo_con_heuristica({"A": [], "Z": []}, "Z", {"A": 1})
    h = HeuristicaConsultada(esp, "Z")
    h("A")
    assert h.notas() == []


def test_en_un_laberinto_la_h_es_manhattan_y_nunca_hay_notas():
    esp = espacio_laberinto([[0, 0], [0, 0]])
    h = HeuristicaConsultada(esp, (1, 1))
    assert (h((0, 0)), h((1, 1))) == (2.0, 0.0)
    assert h.notas() == []


# --- helpers compartidos por los algoritmos ---


def test_nota_de_ruta_inexistente():
    assert NOTA_SIN_RUTA == "No existe ruta del inicio al objetivo"


@pytest.mark.parametrize(
    "valor, texto",
    [
        ("Z", "Z"),
        ("1", "1"),  # un nombre numérico se queda como cadena, sin comillas
        ("Ñandú", "Ñandú"),
        ("con espacio", "con espacio"),
        ("ab", "ab"),
        ("", ""),
        ((0, 2), "(0, 2)"),
        ((1, 2, 3), "(1, 2, 3)"),
        ({"a": 1}, "{'a': 1}"),
        (None, "None"),
        (5, "5"),
        ([0, 0], "[0, 0]"),
    ],
)
def test_describir_estado_es_total(valor, texto):
    assert describir_estado(valor) == texto


def test_describir_estado_no_falla_con_un_objeto_raro():
    class Raro:
        def __repr__(self) -> str:
            return "<raro>"

    assert describir_estado(Raro()) == "<raro>"


@pytest.mark.parametrize(
    "ejemplo, inicio, objetivo",
    [
        ("grafo_lista.json", "A", "H"),
        ("grafo_lista.json", "C", "C"),
        ("laberinto_notas.json", (0, 0), (3, 3)),
    ],
)
def test_problemas_de_entrada_vacio_si_los_extremos_son_estados(ejemplo, inicio, objetivo):
    assert problemas_de_entrada(_espacio(ejemplo), inicio, objetivo) == []


@pytest.mark.parametrize("raro", [{"a": 1}, (1, 2, 3), "ab", None, 5, [0, 0], ("A", "B")])
@pytest.mark.parametrize(
    "ejemplo, valido", [("grafo_lista.json", "A"), ("laberinto_notas.json", (0, 0))]
)
def test_problemas_de_entrada_con_valores_raros_no_lanza(ejemplo, valido, raro):
    esp = _espacio(ejemplo)
    texto = describir_estado(raro)
    assert problemas_de_entrada(esp, raro, valido) == [
        f"El inicio {texto} no es un estado del problema (no existe o está bloqueado)."
    ]
    assert problemas_de_entrada(esp, valido, raro) == [
        f"El objetivo {texto} no es un estado del problema (no existe o está bloqueado)."
    ]
    assert len(problemas_de_entrada(esp, raro, raro)) == 2


def test_problemas_de_entrada_texto_exacto():
    esp = _espacio("laberinto_notas.json")
    assert problemas_de_entrada(esp, (0, 2), (9, 9)) == [
        "El inicio (0, 2) no es un estado del problema (no existe o está bloqueado).",
        "El objetivo (9, 9) no es un estado del problema (no existe o está bloqueado).",
    ]


def test_resultado_entrada_invalida():
    res = resultado_entrada_invalida("DFS", ["nota propia"], ["problema 1", "problema 2"])
    assert res == ResultadoBusqueda(
        algoritmo="DFS",
        encontrada=False,
        ruta=None,
        costo=None,
        orden_expansion=[],
        pasos=[],
        expansiones=0,
        generados=0,
        notas=["nota propia", "problema 1", "problema 2"],
    )
    # No guarda ni modifica la lista de notas que recibe.
    notas = ["nota propia"]
    resultado_entrada_invalida("DFS", notas, ["problema"])
    assert notas == ["nota propia"]


def test_reconstruir_ruta():
    padre = {"A": None, "B": "A", "C": "A", "D": "C"}
    assert reconstruir_ruta(padre, "D") == ["A", "C", "D"]
    assert reconstruir_ruta(padre, "B") == ["A", "B"]
    assert reconstruir_ruta(padre, "A") == ["A"]
    assert reconstruir_ruta({(0, 0): None, (0, 1): (0, 0)}, (0, 1)) == [(0, 0), (0, 1)]


def test_resultado_final_con_ruta():
    esp = _espacio("grafo_costos.json")
    padre = {"A": None, "C": "A", "B": "A", "F": "C", "H": "F"}
    pasos = [_paso(0, "A")]
    res = resultado_final(
        "X",
        esp,
        "H",
        encontrada=True,
        padre=padre,
        orden_expansion=["A", "C", "F", "H"],
        registro=_registro(pasos),
        generados=6,
        notas=["nota propia"],
    )
    assert res == ResultadoBusqueda(
        algoritmo="X",
        encontrada=True,
        ruta=["A", "C", "F", "H"],
        costo=9.0,
        orden_expansion=["A", "C", "F", "H"],
        pasos=pasos,
        expansiones=4,
        generados=6,
        tiempo_s=None,
        notas=["nota propia"],
    )
    assert isinstance(res.costo, float)


def test_resultado_final_sin_ruta_anade_la_nota_sin_modificar_la_lista_recibida():
    esp = _espacio("grafo_costos.json")
    notas = ["nota propia"]
    res = resultado_final(
        "X",
        esp,
        "Z",
        encontrada=False,
        padre={"A": None, "B": "A"},
        orden_expansion=["A", "B"],
        registro=_registro(),
        generados=2,
        notas=notas,
    )
    assert res == ResultadoBusqueda(
        algoritmo="X",
        encontrada=False,
        ruta=None,
        costo=None,
        orden_expansion=["A", "B"],
        pasos=[],
        expansiones=2,
        generados=2,
        notas=["nota propia", NOTA_SIN_RUTA],
    )
    assert notas == ["nota propia"]


def test_resultado_final_no_comparte_la_lista_de_notas():
    esp = _espacio("grafo_costos.json")
    notas = ["nota propia"]
    res = resultado_final(
        "X",
        esp,
        "A",
        encontrada=True,
        padre={"A": None},
        orden_expansion=["A"],
        registro=_registro(),
        generados=1,
        notas=notas,
    )
    assert res.ruta == ["A"] and res.costo == 0.0
    assert res.notas == notas and res.notas is not notas


def test_resultado_final_en_laberinto():
    esp = _espacio("laberinto_notas.json")
    res = resultado_final(
        "X",
        esp,
        (1, 1),
        encontrada=True,
        padre={(0, 0): None, (0, 1): (0, 0), (1, 1): (0, 1)},
        orden_expansion=[(0, 0), (0, 1), (1, 1)],
        registro=_registro(),
        generados=3,
        notas=[],
    )
    assert res.ruta == [(0, 0), (0, 1), (1, 1)]
    assert res.costo == 2.0
    assert res.expansiones == 3


def test_resultado_final_interrumpida_no_afirma_que_no_haya_ruta():
    esp = _espacio("grafo_costos.json")
    notas = ["corte propio"]
    res = resultado_final(
        "X",
        esp,
        "Z",
        encontrada=False,
        padre={"A": None},
        orden_expansion=["A"],
        registro=_registro(),
        generados=1,
        notas=notas,
        interrumpida=True,
    )
    assert res.encontrada is False
    assert res.ruta is None and res.costo is None
    assert res.notas == ["corte propio"]  # sin NOTA_SIN_RUTA: la búsqueda no se agotó
    assert res.notas is not notas
    assert res.expansiones == 1 and res.generados == 1


# --- tope de pasos registrados ---


def _tope(monkeypatch, tope: int) -> None:
    monkeypatch.setattr("integradora.busqueda.resultado.MAX_PASOS_REGISTRADOS", tope)


def test_el_tope_de_pasos_registrados_es_2000():
    assert MAX_PASOS_REGISTRADOS == 2000
    assert PREFIJO_ENTRADA_IGNORADA == "Entrada ignorada"


def test_registro_que_no_registra_nunca_esta_activo():
    registro = RegistroDePasos(False)
    assert registro.activo is False
    registro.agregar(_paso(0))
    registro.omitir()
    assert registro.pasos == []
    assert registro.omitidos == 0  # sin registro no hay nada "recortado" que avisar


def test_registro_activo_hasta_llegar_al_tope(monkeypatch):
    _tope(monkeypatch, 3)
    registro = RegistroDePasos(True)
    for i in range(3):
        assert registro.activo is True
        registro.agregar(_paso(i))
    assert registro.activo is False
    assert [paso.iteracion for paso in registro.pasos] == [0, 1, 2]
    assert registro.omitidos == 0
    registro.omitir()
    registro.omitir()
    assert registro.omitidos == 2
    assert len(registro.pasos) == 3


def test_agregar_pasado_el_tope_no_guarda_y_lo_cuenta(monkeypatch):
    _tope(monkeypatch, 2)
    registro = RegistroDePasos(True)
    for i in range(5):
        registro.agregar(_paso(i))
    assert [paso.iteracion for paso in registro.pasos] == [0, 1]
    assert registro.omitidos == 3


def test_el_tope_se_lee_al_usarlo_no_al_crear_el_registro(monkeypatch):
    registro = RegistroDePasos(True)
    _tope(monkeypatch, 1)
    registro.agregar(_paso(0))
    assert registro.activo is False


def test_registro_arranca_sin_pasos_ni_omitidos_y_cada_uno_tiene_su_lista():
    uno, otro = RegistroDePasos(True), RegistroDePasos(True)
    uno.agregar(_paso(0))
    assert otro.pasos == [] and otro.omitidos == 0


def _cierre(
    registro, notas, *, encontrada=True, interrumpida=False, expansiones=5, algoritmo="X"
):
    """``resultado_final`` de una búsqueda ficticia con ``expansiones`` nodos expandidos."""
    orden = ["A", "B", "C", "D", "E", "F", "G", "H"][:expansiones]
    padre = {"A": None, "B": "A", "C": "A", "D": "B", "E": "B"}
    return resultado_final(
        algoritmo,
        _espacio("grafo_costos.json"),
        "A" if not encontrada else "B",
        encontrada=encontrada,
        padre=padre,
        orden_expansion=orden,
        registro=registro,
        generados=7,
        notas=notas,
        interrumpida=interrumpida,
    )


def _registro_recortado(monkeypatch, tope=2, omitidos=3):
    _tope(monkeypatch, tope)
    registro = RegistroDePasos(True)
    for i in range(tope):
        registro.agregar(_paso(i))
    for _ in range(omitidos):
        registro.omitir()
    return registro


def test_la_nota_del_tope_dice_cuantos_pasos_se_guardaron_y_cuantas_expansiones_hubo(monkeypatch):
    res = _cierre(_registro_recortado(monkeypatch), [])
    assert res.notas == [
        "Solo se registraron los primeros 2 pasos de 5; el algoritmo corrió completo."
    ]
    assert res.notas[0].startswith(PREFIJO_TOPE_DE_PASOS)
    assert len(res.pasos) == 2
    assert res.expansiones == 5  # el resultado no cambia


def test_la_nota_del_tope_con_el_tope_real_usa_enteros_sin_separadores(monkeypatch):
    registro = RegistroDePasos(True)
    registro.pasos.extend(_paso(i) for i in range(MAX_PASOS_REGISTRADOS))
    registro.omitir()
    orden = [f"N{i}" for i in range(2500)]
    res = resultado_final(
        "X",
        _espacio("grafo_costos.json"),
        "A",
        encontrada=True,
        padre={"A": None},
        orden_expansion=orden,
        registro=registro,
        generados=2500,
        notas=[],
    )
    assert res.notas == [
        "Solo se registraron los primeros 2000 pasos de 2500; el algoritmo corrió completo."
    ]


def test_la_nota_del_tope_va_despues_de_las_notas_propias_del_algoritmo(monkeypatch):
    res = _cierre(_registro_recortado(monkeypatch), ["BFS minimiza pasos, no costo"])
    assert res.notas[0] == "BFS minimiza pasos, no costo"
    assert res.notas[1].startswith(PREFIJO_TOPE_DE_PASOS)
    assert len(res.notas) == 2


def test_la_nota_del_tope_va_antes_de_las_entradas_ignoradas_sin_reordenarlas(monkeypatch):
    ignoradas = ["Entrada ignorada: E con costo 9", "Entrada ignorada: G con costo 9"]
    res = _cierre(_registro_recortado(monkeypatch), ["nota propia", *ignoradas])
    assert res.notas[0] == "nota propia"
    assert res.notas[1].startswith(PREFIJO_TOPE_DE_PASOS)
    assert res.notas[2:] == ignoradas

    # Sin notas propias, la del tope abre la lista.
    res = _cierre(_registro_recortado(monkeypatch), list(ignoradas))
    assert res.notas[0].startswith(PREFIJO_TOPE_DE_PASOS)
    assert res.notas[1:] == ignoradas


def test_la_nota_del_tope_va_antes_de_la_de_ruta_inexistente(monkeypatch):
    res = _cierre(_registro_recortado(monkeypatch), ["nota propia"], encontrada=False)
    assert res.notas[0] == "nota propia"
    assert res.notas[1].startswith(PREFIJO_TOPE_DE_PASOS)
    assert res.notas[2] == NOTA_SIN_RUTA
    assert len(res.notas) == 3

    ignoradas = ["Entrada ignorada: E con costo 9"]
    res = _cierre(_registro_recortado(monkeypatch), list(ignoradas), encontrada=False)
    assert res.notas[0].startswith(PREFIJO_TOPE_DE_PASOS)
    assert res.notas[1:] == [*ignoradas, NOTA_SIN_RUTA]


def test_la_nota_del_tope_con_una_busqueda_interrumpida(monkeypatch):
    ignoradas = ["Entrada ignorada: E con costo 9"]
    corte = "UCS requiere costos no negativos: la arista A → B cuesta -1"
    res = _cierre(
        _registro_recortado(monkeypatch), [*ignoradas, corte], encontrada=False, interrumpida=True
    )
    assert res.notas[0].startswith(PREFIJO_TOPE_DE_PASOS)
    assert res.notas[1:] == [*ignoradas, corte]


def test_la_nota_del_tope_aparece_una_sola_vez(monkeypatch):
    registro = _registro_recortado(monkeypatch, omitidos=40)
    res = _cierre(registro, ["a", "Entrada ignorada: B con costo 1"])
    assert sum(nota.startswith(PREFIJO_TOPE_DE_PASOS) for nota in res.notas) == 1


def test_sin_pasos_omitidos_no_hay_nota_del_tope(monkeypatch):
    # Justo en el tope (tantas expansiones como pasos guardados): no se recortó nada.
    _tope(monkeypatch, 5)
    registro = RegistroDePasos(True)
    for i in range(5):
        registro.agregar(_paso(i))
    res = _cierre(registro, ["nota propia"])
    assert res.notas == ["nota propia"]
    assert len(res.pasos) == 5


def test_sin_registrar_no_hay_nota_aunque_haya_muchas_expansiones(monkeypatch):
    _tope(monkeypatch, 2)
    registro = RegistroDePasos(False)
    for _ in range(5):
        registro.omitir()
    res = _cierre(registro, ["nota propia"])
    assert res.notas == ["nota propia"]
    assert res.pasos == []


def test_la_tabla_de_un_resultado_recortado_sigue_avisando_de_su_truncado(monkeypatch):
    # ``pasos_a_dataframe`` compara contra los pasos guardados, no contra las expansiones.
    _tope(monkeypatch, 4)
    registro = RegistroDePasos(True)
    for i in range(4):
        registro.agregar(_paso(i))
    registro.omitir()
    res = _cierre(registro, [], algoritmo="BFS")
    tabla, truncada = pasos_a_dataframe(res, _espacio("grafo_lista.json"), max_filas=3)
    assert len(tabla) == 3 and truncada is True
    tabla, truncada = pasos_a_dataframe(res, _espacio("grafo_lista.json"), max_filas=4)
    assert len(tabla) == 4 and truncada is False


# ---------------------------------------------------------------------------
# Columnas mínimas de traza del manual §8.2 y columna "Padre"
# ---------------------------------------------------------------------------

MINIMAS_DEL_MANUAL = {
    "BFS": ["Paso", "Nodo extraído", "Frontera antes", "Frontera después", "Visitados", "Padre"],
    "DFS": ["Paso", "Nodo extraído", "Frontera antes", "Frontera después", "Visitados", "Padre"],
    "UCS": ["Paso", "Nodo extraído", "Frontera (g, nodo)", "g", "Actualización de costos y padres"],
    "Greedy": ["Paso", "Nodo expandido", "Frontera antes", "Frontera después", "h", "Padre"],
    "A*": [
        "Paso", "Nodo expandido", "Frontera antes", "Frontera después", "g", "h", "f",
        "Actualización de padres",
    ],
}


@pytest.mark.parametrize("algoritmo", list(MINIMAS_DEL_MANUAL))
def test_columnas_minimas_del_manual(algoritmo):
    columnas = COLUMNAS_POR_ALGORITMO[algoritmo]
    for minima in MINIMAS_DEL_MANUAL[algoritmo]:
        assert minima in columnas, f"{algoritmo} no tiene la columna {minima}"
    assert len(columnas) == len(set(columnas))  # sin columnas repetidas


def test_las_columnas_de_astar_son_las_de_bfs_mas_g_h_f_y_la_actualizacion_de_padres():
    assert COLUMNAS_POR_ALGORITMO["A*"] == [
        "Paso", "Frontera antes", "Nodo expandido", "Padre", "g", "h", "f", "Vecinos",
        "Agregados", "Frontera después", "Visitados", "Actualización de padres",
    ]
    assert COLUMNAS_POR_ALGORITMO["Greedy"][:4] == ["Paso", "Frontera antes", "Nodo expandido", "Padre"]


def test_el_padre_se_muestra_como_nombre_del_estado_y_el_inicio_como_guion():
    esp = _espacio("grafo_lista.json")
    pasos = [_paso(0, "A", extra={"padre": None}), _paso(1, "B", extra={"padre": "A"})]
    df, _ = pasos_a_dataframe(_resultado(pasos), esp)
    assert df["Padre"].tolist() == ["—", "A"]
    laberinto = _espacio("laberinto_notas.json")
    paso = _paso(1, (0, 1), extra={"padre": (0, 0)})
    df, _ = pasos_a_dataframe(_resultado([paso]), laberinto)
    assert df["Padre"].tolist() == ["(0, 0)"]


def test_un_paso_sin_padre_declarado_muestra_guion_y_la_tabla_pasa_por_arrow():
    import pyarrow as pa

    esp = _espacio("grafo_lista.json")
    df, _ = pasos_a_dataframe(_resultado([_paso(0, "A"), _paso(1, "B", extra={"padre": "A"})]), esp)
    assert df["Padre"].tolist() == ["—", "A"]
    pa.Table.from_pandas(df)  # texto en toda la columna


# ---------------------------------------------------------------------------
# Condición de terminación (manual §8.3, evidencia 6)
# ---------------------------------------------------------------------------


def _correr(algoritmo: str, espacio, inicio, objetivo):
    from integradora.busqueda import ALGORITMOS

    return ALGORITMOS[algoritmo].funcion(espacio, inicio, objetivo)


def test_condicion_de_terminacion_objetivo_alcanzado():
    res = _correr("BFS", espacio_de_ejemplo("grafo_lista.json"), "A", "H")
    assert condicion_de_terminacion(res) == "Objetivo alcanzado"


def test_condicion_de_terminacion_sin_ruta_es_frontera_vacia():
    espacio = espacio_grafo({"A": ["B"], "B": [], "Z": []})
    res = _correr("DFS", espacio, "A", "Z")
    assert condicion_de_terminacion(res) == "No existe ruta (frontera vacía)"


def test_condicion_de_terminacion_cuando_no_empieza():
    res = _correr("BFS", espacio_grafo({"A": ["B"], "B": []}), "A", "no existe")
    assert condicion_de_terminacion(res) == "No empezó: el inicio o el objetivo no son válidos"


def test_condicion_de_terminacion_busqueda_interrumpida():
    espacio = espacio_grafo_con_costos({"A": {"B": -1.0, "C": 4.0}, "B": {"A": -1.0}, "C": {}})
    res = _correr("UCS", espacio, "A", "C")
    assert not res.encontrada and NOTA_SIN_RUTA not in res.notas
    assert condicion_de_terminacion(res) == "Búsqueda interrumpida antes de agotar la frontera"


def test_condicion_de_terminacion_avisa_del_limite_de_pasos(monkeypatch):
    con_tope(monkeypatch, 3)
    res = _correr("BFS", espacio_de_ejemplo("grafo_lista.json"), "A", "H")
    assert res.encontrada and len(res.pasos) == 3
    assert condicion_de_terminacion(res) == (
        "Objetivo alcanzado (límite de pasos registrados: la tabla muestra solo los primeros 3 "
        f"de {res.expansiones}; el algoritmo corrió completo)"
    )
