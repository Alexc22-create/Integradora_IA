"""Pruebas de las estructuras de resultado y de la tabla de iteraciones."""
import pytest

from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import (
    COLUMNAS_POR_ALGORITMO,
    NOTA_SIN_RUTA,
    Paso,
    ResultadoBusqueda,
    costo_de_ruta,
    describir_estado,
    pasos_a_dataframe,
    problemas_de_entrada,
    reconstruir_ruta,
    resultado_entrada_invalida,
    resultado_final,
)
from integradora.datos.cargador import cargar_ejemplo

COLUMNAS_BFS = [
    "Iteración",
    "Frontera antes",
    "Nodo actual",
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
    assert list(df["Iteración"]) == [1, 2, 3, 4, 5]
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
    assert fila["Iteración"] == 1
    assert fila["Frontera antes"] == "[A]"
    assert fila["Nodo actual"] == "A"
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
    assert fila["Nodo actual"] == "(0, 1)"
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
    assert fila["Nodo actual"] == "1"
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
        ["Iteración", "Nodo actual", "g", "Frontera (g, nodo)", "h"],
    )
    esp = _espacio("grafo_lista.json")
    pasos = [
        _paso(1, "A", extra={"g": 0.0, "Frontera (g, nodo)": [(0.0, "A")], "h": 8.0}),
        _paso(2, "B", extra={"g": 2.0, "Frontera (g, nodo)": [(2.0, "B"), (5.0, "C")]}),
    ]
    df, _ = pasos_a_dataframe(_resultado(pasos, algoritmo="FALSO"), esp)
    assert list(df.columns) == ["Iteración", "Nodo actual", "g", "Frontera (g, nodo)", "h"]
    # Los números de extra se conservan tal cual; las listas se formatean.
    assert list(df["g"]) == [0.0, 2.0]
    assert df.iloc[0]["Frontera (g, nodo)"] == "[(0.0, A)]"
    assert df.iloc[1]["Frontera (g, nodo)"] == "[(2.0, B), (5.0, C)]"
    assert df.iloc[0]["h"] == 8.0
    # Un paso sin esa clave deja la celda vacía en lugar de fallar.
    assert df["h"].isna().iloc[1]


def test_extra_con_estados_de_laberinto_usa_su_nombre(monkeypatch):
    monkeypatch.setitem(COLUMNAS_POR_ALGORITMO, "FALSO", ["Nodo actual", "Frontera (g, nodo)"])
    esp = _espacio("laberinto_notas.json")
    paso = _paso(1, (0, 0), extra={"Frontera (g, nodo)": [(1.0, (0, 1))]})
    df, _ = pasos_a_dataframe(_resultado([paso], algoritmo="FALSO"), esp)
    assert df.iloc[0]["Frontera (g, nodo)"] == "[(1.0, (0, 1))]"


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
        pasos=pasos,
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
        pasos=[],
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
        pasos=[],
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
        pasos=[],
        generados=3,
        notas=[],
    )
    assert res.ruta == [(0, 0), (0, 1), (1, 1)]
    assert res.costo == 2.0
    assert res.expansiones == 3
