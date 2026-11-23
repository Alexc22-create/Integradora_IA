"""Pruebas de la interfaz Streamlit (``app.py``) con ``AppTest``.

``app.py`` llama a ``main()`` a nivel de módulo, así que no se puede importar sin
ejecutarla: las pruebas de funciones sueltas (``markdown_seguro``, ``nombre_unico``...)
cargan el módulo con ``cargar_app_sin_ejecutar``, que le quita esa llamada final.
Todo lo demás se prueba de punta a punta con ``AppTest.from_file``.

Un error inesperado de la app se muestra como ``st.error`` y no como excepción, así
que las pruebas del camino feliz exigen también ``len(at.error) == 0``.
"""
import ast
import re
from pathlib import Path

import pyarrow as pa
import pytest
from streamlit.testing.v1 import AppTest

from integradora.busqueda import ALGORITMOS, Algoritmo
from integradora.busqueda.bfs import bfs
from integradora.busqueda.espacio import crear_espacio
from integradora.busqueda.resultado import (
    NOTA_SIN_RUTA,
    PREFIJO_ENTRADA_IGNORADA,
    PREFIJO_TOPE_DE_PASOS,
    pasos_a_dataframe,
)
from integradora.busqueda.ucs import ucs
from integradora.datos.cargador import cargar_ejemplo, cargar_texto, listar_ejemplos
from integradora.datos.modelos import (
    Incidencia,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ResultadoCarga,
)

RUTA_APP = Path(__file__).resolve().parents[1] / "app.py"
NINGUNO = "(ninguno)"
RUTA_A_H = "Ruta: A → B → E → H"
RUTA_A_H_DE_MENOR_COSTO = "Ruta: A → C → F → H"
# Con una arista negativa (el costo -1 de A a B) UCS no se ofrece; BFS y DFS siguen.
GRAFO_CON_NEGATIVO = '{"A": {"B": -1, "C": 4}, "B": {"A": -1}, "C": {}}'


# ---------------------------------------------------------------------------
# Ayudas
# ---------------------------------------------------------------------------

def nueva_app(archivos: dict[str, ResultadoCarga] | None = None) -> AppTest:
    """App ya ejecutada una vez; ``archivos`` simula los archivos subidos."""
    at = AppTest.from_file(str(RUTA_APP), default_timeout=30)
    if archivos is not None:
        at.session_state["archivos"] = archivos
    return at.run()


def elegir_archivo(at: AppTest, nombre: str) -> AppTest:
    at.selectbox(key="archivo").select(nombre)
    return at.run()


def botones_ejecutar(at: AppTest) -> list:
    return [boton for boton in at.button if boton.label == "Ejecutar"]


def ejecutar(at: AppTest) -> AppTest:
    botones = botones_ejecutar(at)
    assert len(botones) == 1, "debe haber exactamente un botón Ejecutar"
    botones[0].click()
    return at.run()


def elegir_nodos(at: AppTest, archivo: str, inicio: str, objetivo: str) -> AppTest:
    at.selectbox(key=f"inicio::{archivo}").select(inicio)
    at.selectbox(key=f"objetivo::{archivo}").select(objetivo)
    return at.run()


def textos_markdown(at: AppTest) -> list[str]:
    """Todo texto que Streamlit interpreta como markdown (para revisar el escapado)."""
    tipos = ("markdown", "caption", "success", "info", "warning", "error",
             "subheader", "header", "title")
    return [elemento.value for tipo in tipos for elemento in getattr(at, tipo)]


def claves_de_widgets(at: AppTest) -> set[str]:
    tipos = ("selectbox", "number_input", "multiselect")
    return {widget.key for tipo in tipos for widget in at.get(tipo) if widget.key}


def cargar_app_sin_ejecutar() -> dict:
    """Namespace de ``app.py`` ejecutado sin su ``main()`` final (ver el docstring del módulo)."""
    arbol = ast.parse(RUTA_APP.read_text(encoding="utf-8"))
    arbol.body = [nodo for nodo in arbol.body if not _es_llamada_a_main(nodo)]
    namespace = {"__name__": "app_bajo_prueba", "__file__": str(RUTA_APP)}
    exec(compile(arbol, str(RUTA_APP), "exec"), namespace)
    return namespace


def _es_llamada_a_main(nodo: ast.stmt) -> bool:
    return (
        isinstance(nodo, ast.Expr)
        and isinstance(nodo.value, ast.Call)
        and isinstance(nodo.value.func, ast.Name)
        and nodo.value.func.id == "main"
    )


def desescapar(texto: str) -> str:
    """Lo que CommonMark muestra de ``texto``: quita la barra de todo signo ASCII escapado."""
    return re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", texto)


# ---------------------------------------------------------------------------
# Las cuatro pruebas del brief
# ---------------------------------------------------------------------------

def test_ejemplo_grafo_ejecuta_bfs_y_dfs():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)

    assert not at.exception
    assert len(at.error) == 0
    assert RUTA_A_H in [exito.value for exito in at.success]
    assert len(at.dataframe) >= 2
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS"]


def test_cambio_de_archivo_no_arrastra_estado():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)
    assert len(at.dataframe) == 3

    elegir_archivo(at, "laberinto_clase.json")
    assert not at.exception
    claves = claves_de_widgets(at)
    assert "inicio::grafo_lista.json" not in claves
    assert "objetivo::grafo_lista.json" not in claves
    assert "algoritmos::grafo_lista.json" not in claves
    assert {"inicio_fila::laberinto_clase.json", "objetivo_col::laberinto_clase.json"} <= claves
    # ni la tabla ni la ruta de otro archivo
    assert len(at.dataframe) == 0
    assert len(at.success) == 0

    elegir_archivo(at, "grafo_lista.json")
    assert not at.exception
    # El estado de los widgets del otro archivo no se conserva: otra vez sin elegir.
    assert [error.value.count("Falta elegir") for error in at.error] == [1, 1]
    assert "inicio::grafo_lista.json" in claves_de_widgets(at)
    assert at.selectbox(key="inicio::grafo_lista.json").value is None
    assert len(at.dataframe) == 0

    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)
    assert not at.exception
    assert RUTA_A_H in [exito.value for exito in at.success]


def test_archivo_invalido_sin_traceback():
    at = nueva_app({"malo.json": cargar_texto("{}")})
    elegir_archivo(at, "malo.json")

    assert not at.exception
    assert len(at.error) > 0
    assert botones_ejecutar(at) == []
    assert len(at.dataframe) == 0


def test_seleccion_invalida_bloquea():
    at = nueva_app()
    elegir_archivo(at, "laberinto_notas.json")
    at.number_input(key="inicio_fila::laberinto_notas.json").set_value(0)
    at.number_input(key="inicio_col::laberinto_notas.json").set_value(2)
    at.run()

    assert not at.exception
    assert any("pared" in error.value for error in at.error)
    (boton,) = botones_ejecutar(at)
    assert boton.disabled
    assert len(at.dataframe) == 0
    assert len(at.success) == 0


# ---------------------------------------------------------------------------
# markdown_seguro y nombre_unico (ruling N)
# ---------------------------------------------------------------------------

CASOS_DE_ESCAPADO = [
    # Los nombres corrientes quedan igual.
    ("A", "A"),
    ("Ñandú", "Ñandú"),
    ("con espacio", "con espacio"),
    ("x12", "x12"),
    ("(0, 0)", "(0, 0)"),
    ("Ruta: A", "Ruta: A"),
    # Lo que Streamlit interpretaría como matemática, énfasis, enlaces, código, etc.
    ("$\\foo$", "\\$\\\\foo\\$"),
    ("**x**", "\\*\\*x\\*\\*"),
    ("_a_", "\\_a\\_"),
    ("[a](http://x)", "\\[a\\](http\\://x)"),
    ("`code`", "\\`code\\`"),
    ("<b>x</b>", "\\<b\\>x\\</b\\>"),
    ("# titulo", "\\# titulo"),
    ("a|b", "a\\|b"),
    ("~~tachado~~", "\\~\\~tachado\\~\\~"),
    ("&amp;", "\\&amp;"),
    (":red[hola]", "\\:red\\[hola\\]"),
    ("a\\b", "a\\\\b"),
    # Un salto de línea en un nombre no puede abrir otro bloque.
    ("a\nb", "a b"),
    ("a\r\n- b", "a - b"),
    ("a\n\n\nb", "a b"),
    ("a\vb", "a b"),
    ("a\fb", "a b"),
    ("a" + chr(0x85) + "b", "a b"),
    ("a" + chr(0x2028) + "b", "a b"),
    ("a" + chr(0x2029) + "b", "a b"),
    # Marcas de lista al inicio del texto.
    ("- x", "\\- x"),
    ("+ x", "\\+ x"),
    ("1. x", "1\\. x"),
    ("2) x", "2\\) x"),
    # Lo que no es texto también se muestra.
    (5, "5"),
    (None, "None"),
    ("", ""),
]


@pytest.mark.parametrize("texto, esperado", CASOS_DE_ESCAPADO)
def test_markdown_seguro_contrato(texto, esperado):
    markdown_seguro = cargar_app_sin_ejecutar()["markdown_seguro"]
    assert markdown_seguro(texto) == esperado


def test_markdown_seguro_conserva_todo_el_texto():
    """Con cualquier signo ASCII, lo que se ve (sin las barras) es el texto original."""
    markdown_seguro = cargar_app_sin_ejecutar()["markdown_seguro"]
    for codigo in range(32, 127):
        for plantilla in ("{}", "a{}b", "{}{}", "{} x", "Ruta: {}"):
            texto = plantilla.format(chr(codigo), chr(codigo))
            seguro = markdown_seguro(texto)
            assert desescapar(seguro) == texto, (texto, seguro)
            assert "\n" not in seguro


def test_nombre_unico():
    nombre_unico = cargar_app_sin_ejecutar()["nombre_unico"]
    assert nombre_unico("g.json", set()) == "g.json"
    assert nombre_unico("g.json", {"otro.json"}) == "g.json"
    assert nombre_unico("g.json", {"g.json"}) == "g (2).json"
    assert nombre_unico("g.json", {"g.json", "g (2).json"}) == "g (3).json"
    assert nombre_unico("sin_extension", {"sin_extension"}) == "sin_extension (2)"


def test_opciones_de_algoritmos_filtra_por_heuristica(monkeypatch):
    modulo = cargar_app_sin_ejecutar()
    monkeypatch.setitem(modulo["ALGORITMOS"], "Heur", Algoritmo("Heur", bfs, True))
    opciones = modulo["opciones_de_algoritmos"]

    extendido = crear_espacio(cargar_ejemplo("grafo_extendido.json").problema)  # h hacia H
    assert opciones(extendido, "H", False) == ["BFS", "DFS", "UCS", "Greedy", "A*", "Heur"]
    assert opciones(extendido, "G", False) == ["BFS", "DFS", "UCS"]
    assert opciones(extendido, None, False) == ["BFS", "DFS", "UCS"]
    sin_h = crear_espacio(cargar_ejemplo("grafo_lista.json").problema)
    assert opciones(sin_h, "H", False) == ["BFS", "DFS", "UCS"]
    laberinto = crear_espacio(cargar_ejemplo("laberinto_notas.json").problema)
    # Manhattan siempre
    assert opciones(laberinto, (3, 3), False) == ["BFS", "DFS", "UCS", "Greedy", "A*", "Heur"]


def test_opciones_de_algoritmos_excluye_los_que_exigen_costos_no_negativos(monkeypatch):
    modulo = cargar_app_sin_ejecutar()
    opciones = modulo["opciones_de_algoritmos"]
    costos = crear_espacio(cargar_ejemplo("grafo_costos.json").problema)
    assert opciones(costos, "H", False) == ["BFS", "DFS", "UCS"]
    assert opciones(costos, "H", True) == ["BFS", "DFS"]

    # El filtro sigue el campo del registro, no el nombre del algoritmo, y se suma al de h(n).
    monkeypatch.setitem(modulo["ALGORITMOS"], "Neg", Algoritmo("Neg", bfs, False, True))
    monkeypatch.setitem(modulo["ALGORITMOS"], "Libre", Algoritmo("Libre", bfs, False, False))
    monkeypatch.setitem(modulo["ALGORITMOS"], "HeurNeg", Algoritmo("HeurNeg", bfs, True, True))
    extendido = crear_espacio(cargar_ejemplo("grafo_extendido.json").problema)  # h hacia H
    assert opciones(extendido, "H", False) == [
        "BFS", "DFS", "UCS", "Greedy", "A*", "Neg", "Libre", "HeurNeg"
    ]
    assert opciones(extendido, "H", True) == ["BFS", "DFS", "Libre"]
    assert opciones(extendido, "G", True) == ["BFS", "DFS", "Libre"]


def test_tiene_costos_negativos_solo_en_grafos_con_una_arista_negativa():
    tiene_costos_negativos = cargar_app_sin_ejecutar()["tiene_costos_negativos"]
    assert tiene_costos_negativos(cargar_ejemplo("grafo_costos.json").problema) is False
    assert tiene_costos_negativos(cargar_ejemplo("grafo_lista.json").problema) is False
    assert tiene_costos_negativos(cargar_ejemplo("laberinto_clase.json").problema) is False
    assert tiene_costos_negativos(cargar_texto(GRAFO_CON_NEGATIVO).problema) is True
    # Cero no es negativo.
    cero = ProblemaGrafo({"A": {"B": 0.0}, "B": {}}, True, True, "grafo")
    assert tiene_costos_negativos(cero) is False


def test_app_llama_a_main_al_final():
    arbol = ast.parse(RUTA_APP.read_text(encoding="utf-8"))
    assert _es_llamada_a_main(arbol.body[-1])


# ---------------------------------------------------------------------------
# Pantalla de inicio, selección de archivo y valores por defecto (ruling P)
# ---------------------------------------------------------------------------

def test_sin_archivo_muestra_ayuda():
    at = nueva_app()
    assert not at.exception
    assert at.selectbox(key="archivo").value == NINGUNO
    assert at.selectbox(key="archivo").options[0] == NINGUNO
    assert set(listar_ejemplos()) <= set(at.selectbox(key="archivo").options)
    assert len(at.info) == 1
    assert botones_ejecutar(at) == []


@pytest.mark.parametrize(
    "archivo, descripcion",
    [
        ("grafo_lista.json", "Grafo no dirigido sin costos: 8 nodos y 10 aristas."),
        ("grafo_costos.json", "Grafo no dirigido con costos: 8 nodos y 10 aristas."),
        ("arbol_dirigido.json", "Árbol dirigido sin costos: 4 nodos y 3 aristas."),
        ("laberinto_clase.json", "Laberinto de 10 filas por 12 columnas."),
    ],
)
def test_el_resumen_dice_que_se_detecto(archivo, descripcion):
    at = nueva_app()
    elegir_archivo(at, archivo)
    resumenes = [caption.value for caption in at.caption]
    assert any(resumen.endswith(descripcion) for resumen in resumenes), resumenes


def test_el_resumen_usa_el_singular():
    at = nueva_app({"solo.json": cargar_texto('{"A": []}')})
    elegir_archivo(at, "solo.json")
    assert any("1 nodo y 0 aristas" in caption.value for caption in at.caption)


def test_grafo_sin_inicio_ni_objetivo_no_preselecciona_nada():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    assert at.selectbox(key="inicio::grafo_lista.json").value is None
    assert at.selectbox(key="objetivo::grafo_lista.json").value is None
    assert len(at.error) > 0  # "falta elegir"
    (boton,) = botones_ejecutar(at)
    assert boton.disabled
    assert len(at.dataframe) == 0


def test_grafo_con_inicio_y_objetivo_en_el_archivo_los_preselecciona():
    at = nueva_app()
    elegir_archivo(at, "grafo_extendido.json")
    assert at.selectbox(key="inicio::grafo_extendido.json").value == "A"
    assert at.selectbox(key="objetivo::grafo_extendido.json").value == "H"
    assert len(at.error) == 0
    (boton,) = botones_ejecutar(at)
    assert not boton.disabled


def test_laberinto_sin_inicio_ni_objetivo_usa_las_esquinas():
    at = nueva_app()
    elegir_archivo(at, "laberinto_notas.json")  # 4 x 4
    valores = {}
    for nombre in ("inicio_fila", "inicio_col", "objetivo_fila", "objetivo_col"):
        entrada = at.number_input(key=f"{nombre}::laberinto_notas.json")
        valores[nombre] = entrada.value
        assert type(entrada.value) is int
        assert (entrada.min, entrada.step) == (0, 1)
        assert entrada.max == 3
    assert valores == {"inicio_fila": 0, "inicio_col": 0, "objetivo_fila": 3, "objetivo_col": 3}
    assert len(at.error) == 0

    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert any(exito.value.startswith("Ruta: (0, 0) → ") for exito in at.success)
    assert len(at.dataframe) == len(ALGORITMOS)  # un laberinto ofrece todos, Greedy incluido


def test_laberinto_con_inicio_y_objetivo_en_el_archivo_los_preselecciona():
    at = nueva_app()
    elegir_archivo(at, "laberinto_clase.json")  # 10 x 12, de (0, 0) a (9, 11)
    assert at.number_input(key="inicio_fila::laberinto_clase.json").value == 0
    assert at.number_input(key="inicio_col::laberinto_clase.json").value == 0
    assert at.number_input(key="objetivo_fila::laberinto_clase.json").value == 9
    assert at.number_input(key="objetivo_col::laberinto_clase.json").value == 11
    assert at.number_input(key="objetivo_col::laberinto_clase.json").max == 11


def test_laberinto_muestra_vista_previa_sin_resultados():
    at = nueva_app()
    elegir_archivo(at, "laberinto_clase.json")
    assert len(at.get("image")) == 1  # solo la vista previa
    ejecutar(at)
    assert len(at.get("image")) == 1 + len(ALGORITMOS)  # vista previa + una gráfica por algoritmo


def test_extremos_del_archivo_fuera_del_laberinto_se_avisan_y_se_ignoran():
    problema = ProblemaLaberinto(matriz=[[0, 0], [0, 0]], inicio=(5, 5), objetivo=(1, 1))
    at = nueva_app({"fuera.json": ResultadoCarga(problema, [])})
    elegir_archivo(at, "fuera.json")
    assert not at.exception
    assert at.number_input(key="inicio_fila::fuera.json").value == 0  # la esquina, no (5, 5)
    assert at.number_input(key="objetivo_fila::fuera.json").value == 1  # este sí era válido
    assert any("fuera del laberinto" in aviso.value for aviso in at.warning)


def test_extremo_del_archivo_que_no_es_un_nodo_se_avisa_y_no_se_preselecciona():
    problema = ProblemaGrafo(
        adyacencia={"A": {"B": 1.0}, "B": {}}, dirigido=True, ponderado=False,
        tipo="grafo", inicio="Z", objetivo="B",
    )
    at = nueva_app({"zeta.json": ResultadoCarga(problema, [])})
    elegir_archivo(at, "zeta.json")
    assert not at.exception
    assert at.selectbox(key="inicio::zeta.json").value is None
    assert at.selectbox(key="objetivo::zeta.json").value == "B"
    assert any("Z" in aviso.value and "no existe" in aviso.value for aviso in at.warning)


def test_una_celda_incompleta_es_none():
    """Si Streamlit devolviera ``None`` por un campo vacío, se pide elegir y no se valida a medias."""
    como_celda = cargar_app_sin_ejecutar()["_como_celda"]
    assert como_celda(1, 2) == (1, 2)
    assert como_celda(None, 2) is None
    assert como_celda(1, None) is None
    assert como_celda(None, None) is None


def test_laberinto_de_una_celda_funciona():
    at = nueva_app({"uno.json": ResultadoCarga(ProblemaLaberinto(matriz=[[0]]), [])})
    elegir_archivo(at, "uno.json")
    assert not at.exception
    assert len(at.error) == 0
    ejecutar(at)
    assert not at.exception
    assert "Ruta: (0, 0)" in [exito.value for exito in at.success]


def test_laberinto_con_inicio_en_pared_se_ve_en_la_vista_previa_y_bloquea():
    problema = ProblemaLaberinto(matriz=[[0, 1], [0, 0]], inicio=(0, 1), objetivo=(1, 1))
    at = nueva_app({"pared.json": ResultadoCarga(problema, [])})
    elegir_archivo(at, "pared.json")
    assert any("pared" in error.value for error in at.error)
    (boton,) = botones_ejecutar(at)
    assert boton.disabled


# ---------------------------------------------------------------------------
# Carga: incidencias, optimización, archivos subidos
# ---------------------------------------------------------------------------

def test_archivo_con_advertencias_se_muestra_y_se_puede_ejecutar():
    carga = cargar_texto('{"A": ["B"]}')  # B aparece solo como vecino: advertencia
    assert carga.ok and any(i.severidad == "advertencia" for i in carga.incidencias)
    at = nueva_app({"aviso.json": carga})
    elegir_archivo(at, "aviso.json")
    assert any("B" in aviso.value for aviso in at.warning)
    elegir_nodos(at, "aviso.json", "A", "B")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert "Ruta: A → B" in [exito.value for exito in at.success]


def test_errores_de_carga_muestran_mensaje_y_sugerencia():
    at = nueva_app({"malo.json": cargar_texto("{}")})
    elegir_archivo(at, "malo.json")
    (error,) = at.error
    assert "vacío" in error.value
    assert "Sugerencia" in error.value


@pytest.mark.parametrize(
    "contenido",
    [
        "", "null", "[1, 2]", '{"A": 1}', '{"A": ["B"], "B": {"C": 1}}', "{",
        '{"laberinto": [[0], [0, 0]]}',
    ],
)
def test_archivos_hostiles_no_producen_traceback(contenido):
    at = nueva_app({"hostil.json": cargar_texto(contenido)})
    elegir_archivo(at, "hostil.json")
    assert not at.exception
    assert len(at.error) > 0
    assert botones_ejecutar(at) == []


def test_error_inesperado_muestra_un_mensaje_generico(monkeypatch):
    def falla(nombre):
        raise RuntimeError("falla de prueba")

    monkeypatch.setattr("integradora.datos.cargador.cargar_ejemplo", falla)
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    assert not at.exception
    (error,) = at.error
    assert "inesperado" in error.value
    assert "RuntimeError" in error.value
    assert "falla de prueba" not in error.value
    assert "Traceback" not in error.value


def test_optimizacion_se_carga_sin_errores():
    at = nueva_app()
    elegir_archivo(at, "optimizacion_funcion.json")
    assert not at.exception
    assert len(at.error) == 0
    assert len(at.dataframe) == 0


def test_subir_un_archivo_lo_ofrece_y_se_ejecuta():
    at = nueva_app()
    at.file_uploader[0].set_value(
        [("mi_grafo.json", b'{"A": ["B"], "B": ["C"], "C": []}', "application/json")]
    )
    at.run()
    assert not at.exception
    assert "mi_grafo.json" in at.selectbox(key="archivo").options
    assert at.session_state["archivos"]["mi_grafo.json"].ok

    elegir_archivo(at, "mi_grafo.json")
    elegir_nodos(at, "mi_grafo.json", "A", "C")
    ejecutar(at)
    assert not at.exception
    assert "Ruta: A → B → C" in [exito.value for exito in at.success]


def test_subir_un_archivo_invalido_muestra_el_error_al_elegirlo():
    at = nueva_app()
    at.file_uploader[0].set_value([("roto.json", b'{"A": ', "application/json")]).run()
    assert not at.exception
    elegir_archivo(at, "roto.json")
    assert not at.exception
    assert any("JSON válido" in error.value for error in at.error)


def test_subir_un_archivo_con_el_nombre_de_un_ejemplo_no_lo_pisa():
    at = nueva_app()
    propio = b'{"X": ["Y"], "Y": []}'
    at.file_uploader[0].set_value([("grafo_lista.json", propio, "application/json")]).run()
    assert not at.exception
    opciones = at.selectbox(key="archivo").options
    assert opciones.count("grafo_lista.json") == 1
    assert "grafo_lista (2).json" in opciones

    elegir_archivo(at, "grafo_lista.json")  # sigue siendo el ejemplo
    assert "A" in at.selectbox(key="inicio::grafo_lista.json").options
    elegir_archivo(at, "grafo_lista (2).json")  # el subido
    assert at.selectbox(key="inicio::grafo_lista (2).json").options == ["X", "Y"]


def test_dos_archivos_subidos_con_el_mismo_nombre_se_distinguen():
    at = nueva_app()
    at.file_uploader[0].set_value([
        ("g.json", b'{"A": []}', "application/json"),
        ("g.json", b'{"B": []}', "application/json"),
    ]).run()
    assert not at.exception
    assert {"g.json", "g (2).json"} <= set(at.selectbox(key="archivo").options)
    elegir_archivo(at, "g.json")
    assert at.selectbox(key="inicio::g.json").options == ["A"]
    elegir_archivo(at, "g (2).json")
    assert at.selectbox(key="inicio::g (2).json").options == ["B"]


def test_quitar_el_archivo_subido_lo_retira_de_la_lista():
    at = nueva_app()
    at.file_uploader[0].set_value([("tmp.json", b'{"A": []}', "application/json")]).run()
    elegir_archivo(at, "tmp.json")
    assert at.selectbox(key="archivo").value == "tmp.json"

    at.file_uploader[0].clear().run()
    assert not at.exception
    assert "tmp.json" not in at.selectbox(key="archivo").options
    assert at.selectbox(key="archivo").value == NINGUNO
    assert "tmp.json" not in at.session_state["archivos"]


def test_los_archivos_de_session_state_sobreviven_a_un_uploader_vacio():
    at = nueva_app({"manual.json": cargar_texto('{"A": []}')})
    at.run()
    assert "manual.json" in at.selectbox(key="archivo").options


def test_resubir_un_archivo_con_otro_contenido_descarta_los_resultados_viejos():
    at = nueva_app()
    at.file_uploader[0].set_value([("g.json", b'{"A": ["B"], "B": []}', "application/json")]).run()
    elegir_archivo(at, "g.json")
    elegir_nodos(at, "g.json", "A", "B")
    ejecutar(at)
    assert "Ruta: A → B" in [exito.value for exito in at.success]

    nuevo = b'{"A": ["B"], "B": ["C"], "C": []}'
    at.file_uploader[0].set_value([("g.json", nuevo, "application/json")]).run()
    assert not at.exception
    assert len(at.dataframe) == 0
    assert "ultima_ejecucion" not in at.session_state


# ---------------------------------------------------------------------------
# Ejecución, resultados y persistencia (ruling O)
# ---------------------------------------------------------------------------

def test_la_ultima_ejecucion_vive_en_un_solo_hueco():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)

    ultima = at.session_state["ultima_ejecucion"]
    assert set(ultima) == {"archivo", "firma", "resultados"}
    assert ultima["archivo"] == "grafo_lista.json"
    assert ultima["firma"] == ("A", "H", ("BFS", "DFS", "UCS"))
    assert list(ultima["resultados"]) == ["BFS", "DFS", "UCS"]
    assert ultima["resultados"]["BFS"].ruta == ["A", "B", "E", "H"]


def test_los_resultados_sobreviven_a_otro_rerun_y_no_se_muestran_obsoletos():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)
    assert len(at.dataframe) == 3

    at.run()  # un rerun cualquiera (lo que causaría otro widget)
    assert not at.exception
    assert len(at.dataframe) == 3
    assert RUTA_A_H in [exito.value for exito in at.success]

    at.selectbox(key="objetivo::grafo_lista.json").select("G").run()  # firma distinta
    assert len(at.dataframe) == 0
    assert len(at.success) == 0
    assert len(at.error) == 0

    at.selectbox(key="objetivo::grafo_lista.json").select("H").run()  # vuelve a coincidir
    assert len(at.dataframe) == 3

    at.multiselect(key="algoritmos::grafo_lista.json").unselect("DFS").run()  # otra firma
    assert len(at.dataframe) == 0


def test_ejecutar_sobrescribe_el_hueco():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)
    elegir_nodos(at, "grafo_lista.json", "A", "G")
    assert len(at.dataframe) == 0
    ejecutar(at)

    assert at.session_state["ultima_ejecucion"]["firma"] == ("A", "G", ("BFS", "DFS", "UCS"))
    rutas = [exito.value for exito in at.success]
    assert rutas
    assert all(ruta.startswith("Ruta: A → ") and ruta.endswith(" → G") for ruta in rutas)
    assert RUTA_A_H not in rutas
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    assert len(at.dataframe) == 0  # el hueco ya es el de G


def test_los_resultados_de_un_archivo_no_aparecen_en_otro_con_la_misma_seleccion():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)
    assert len(at.dataframe) == 3

    elegir_archivo(at, "grafo_costos.json")  # también tiene los nodos A..H
    elegir_nodos(at, "grafo_costos.json", "A", "H")  # misma firma que la corrida anterior
    assert at.session_state["ultima_ejecucion"]["archivo"] == "grafo_lista.json"
    assert len(at.dataframe) == 0
    assert len(at.success) == 0


def test_los_algoritmos_siempre_van_en_el_orden_del_registro():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    at.multiselect(key="algoritmos::grafo_lista.json").set_value(["DFS", "BFS"]).run()
    ejecutar(at)

    assert at.session_state["ultima_ejecucion"]["firma"][2] == ("BFS", "DFS")
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS"]
    assert len(at.dataframe) == 2


def test_un_solo_algoritmo_y_cero_algoritmos():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    at.multiselect(key="algoritmos::grafo_lista.json").set_value(["BFS"]).run()
    ejecutar(at)
    assert [pestana.label for pestana in at.tabs] == ["BFS"]
    assert len(at.dataframe) == 1

    at.multiselect(key="algoritmos::grafo_lista.json").unselect("BFS").run()
    assert not at.exception
    assert len(at.warning) == 1
    assert "al menos un algoritmo" in at.warning[0].value
    (boton,) = botones_ejecutar(at)
    assert boton.disabled
    assert len(at.dataframe) == 0


def test_objetivo_inalcanzable_no_es_un_error():
    at = nueva_app()
    elegir_archivo(at, "arbol_dirigido.json")
    elegir_nodos(at, "arbol_dirigido.json", "x3", "x0")  # el árbol es dirigido: sin camino
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert len(at.success) == 0
    assert any("No existe ruta" in aviso.value for aviso in at.warning)
    assert len(at.dataframe) == 3


def test_inicio_igual_al_objetivo_se_ejecuta():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "C", "C")
    ejecutar(at)
    assert not at.exception
    assert "Ruta: C" in [exito.value for exito in at.success]


def test_las_opciones_de_algoritmos_siguen_al_objetivo(monkeypatch):
    monkeypatch.setitem(ALGORITMOS, "Heur", Algoritmo("Heur", bfs, True))
    at = nueva_app()
    elegir_archivo(at, "grafo_extendido.json")  # h declarada solo hacia H
    clave = "algoritmos::grafo_extendido.json"
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS", "Greedy", "A*", "Heur"]
    # por defecto, todas
    assert at.multiselect(key=clave).value == ["BFS", "DFS", "UCS", "Greedy", "A*", "Heur"]

    at.selectbox(key="objetivo::grafo_extendido.json").select("G").run()
    assert not at.exception
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS"]

    elegir_archivo(at, "grafo_lista.json")  # sin heurística
    assert at.multiselect(key="algoritmos::grafo_lista.json").options == ["BFS", "DFS", "UCS"]


def test_un_grafo_con_costo_negativo_no_ofrece_ucs_pero_si_bfs_y_dfs():
    at = nueva_app({"negativo.json": cargar_texto(GRAFO_CON_NEGATIVO)})
    elegir_archivo(at, "negativo.json")
    elegir_nodos(at, "negativo.json", "A", "C")
    clave = "algoritmos::negativo.json"

    assert not at.exception
    assert at.multiselect(key=clave).options == ["BFS", "DFS"]
    assert at.multiselect(key=clave).value == ["BFS", "DFS"]
    # El aviso del validador explica por qué (el archivo se carga igual).
    assert any("costo negativo" in aviso.value for aviso in at.warning)
    assert any("se excluyen UCS" in aviso.value for aviso in at.warning)

    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS"]
    assert len(at.dataframe) == 2
    assert at.session_state["ultima_ejecucion"]["firma"] == ("A", "C", ("BFS", "DFS"))

    # Cambiar el objetivo no devuelve UCS mientras el grafo siga teniendo la arista negativa.
    at.selectbox(key="objetivo::negativo.json").select("B").run()
    assert not at.exception
    assert at.multiselect(key=clave).options == ["BFS", "DFS"]


def test_un_grafo_sin_costos_negativos_ofrece_ucs_y_lo_ejecuta():
    at = nueva_app()
    elegir_archivo(at, "grafo_costos.json")
    elegir_nodos(at, "grafo_costos.json", "A", "H")
    assert at.multiselect(key="algoritmos::grafo_costos.json").options == ["BFS", "DFS", "UCS"]

    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS"]
    assert RUTA_A_H_DE_MENOR_COSTO in [exito.value for exito in at.success]
    # Las entradas obsoletas de UCS se avisan como notas de su pestaña.
    notas = [aviso.value for aviso in at.info]
    assert "Entrada ignorada: E con costo 9" in notas
    assert "Entrada ignorada: G con costo 9" in notas
    tabla_ucs = at.dataframe[2].value
    assert list(tabla_ucs.columns) == [
        "Iteración",
        "Frontera (g, nodo)",
        "Nodo actual",
        "g",
        "Vecinos con nuevo costo",
        "Mejoras",
        "Mejores costos",
    ]
    assert "E: 9 → 6, F: 7" in tabla_ucs["Mejoras"].tolist()


def test_greedy_se_ofrece_solo_con_h_hacia_el_objetivo_y_se_ejecuta():
    at = nueva_app()
    elegir_archivo(at, "grafo_extendido.json")  # h declarada solo hacia H; el objetivo es H
    clave = "algoritmos::grafo_extendido.json"
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS", "Greedy", "A*"]
    assert at.multiselect(key=clave).value == ["BFS", "DFS", "UCS", "Greedy", "A*"]

    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS", "Greedy", "A*"]
    greedy_tab = at.tabs[3]
    assert [exito.value for exito in greedy_tab.success] == [RUTA_A_H_DE_MENOR_COSTO]
    tabla = greedy_tab.dataframe[0].value
    assert list(tabla.columns) == [
        "Iteración", "Frontera antes", "Nodo actual", "h", "Vecinos", "Agregados",
        "Frontera después", "Visitados",
    ]
    assert tabla["h"].tolist() == [8.0, 4.0, 2.0, 0.0]
    assert tabla["Frontera después"].tolist()[0] == "[(4, C), (10, B)]"
    assert "**Costo:** 9 · **Expansiones:** 4 · **Generados:** 6" in valores(greedy_tab.markdown)

    # Con otro objetivo (G) la h declarada no sirve: Greedy deja de ofrecerse (y de tener pestaña).
    at.selectbox(key="objetivo::grafo_extendido.json").select("G").run()
    assert not at.exception
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS"]
    assert "Greedy" not in at.multiselect(key=clave).value
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS"]


def test_greedy_corre_en_el_laberinto_de_clase():
    at = nueva_app()
    elegir_archivo(at, "laberinto_clase.json")
    clave = "algoritmos::laberinto_clase.json"
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS", "Greedy", "A*"]  # Manhattan siempre
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    greedy_tab = at.tabs[3]
    (ruta,) = [exito.value for exito in greedy_tab.success]
    assert ruta.startswith("Ruta: (0, 0) → ") and ruta.endswith(" → (9, 11)")
    assert list(greedy_tab.dataframe[0].value.columns)[3] == "h"


GRAFO_CON_NEGATIVO_Y_H = (
    '{"tipo": "grafo", "dirigido": true,'
    ' "grafo": {"A": {"B": -1, "C": 4}, "B": {"A": -1}, "C": {}},'
    ' "heuristica": {"objetivo": "C", "valores": {"A": 3, "B": 1, "C": 0}}}'
)


def test_un_grafo_con_costo_negativo_no_ofrece_greedy_aunque_tenga_h():
    carga = cargar_texto(GRAFO_CON_NEGATIVO_Y_H)
    assert carga.ok
    opciones = cargar_app_sin_ejecutar()["opciones_de_algoritmos"]
    espacio = crear_espacio(carga.problema)
    assert espacio.tiene_heuristica("C")
    # Sin la arista negativa Greedy y A* se ofrecerían: los excluye el costo negativo, no la
    # falta de h.
    assert opciones(espacio, "C", False) == ["BFS", "DFS", "UCS", "Greedy", "A*"]
    assert opciones(espacio, "C", True) == ["BFS", "DFS"]

    at = nueva_app({"negativo_con_h.json": carga})
    elegir_archivo(at, "negativo_con_h.json")
    elegir_nodos(at, "negativo_con_h.json", "A", "C")
    assert at.multiselect(key="algoritmos::negativo_con_h.json").options == ["BFS", "DFS"]
    assert any("se excluyen UCS, Greedy y A" in aviso.value for aviso in at.warning)
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS"]


GRAFO_CON_H_PARCIAL = (
    '{"tipo": "grafo", "dirigido": true,'
    ' "grafo": {"A": {"B": 1, "C": 1}, "B": {"Z": 1}, "C": {}, "Z": {}},'
    ' "heuristica": {"objetivo": "Z", "valores": {"A": 2, "Z": 0}}}'
)


def test_greedy_con_h_parcial_muestra_la_nota_y_el_infinito_sin_errores():
    at = nueva_app({"parcial.json": cargar_texto(GRAFO_CON_H_PARCIAL)})
    elegir_archivo(at, "parcial.json")
    elegir_nodos(at, "parcial.json", "A", "Z")
    at.multiselect(key="algoritmos::parcial.json").set_value(["Greedy"]).run()
    ejecutar(at)

    assert not at.exception
    assert len(at.error) == 0
    assert valores(at.success) == ["Ruta: A → B → Z"]
    assert "Sin h declarada (se trata como infinita): B, C" in valores(at.info)
    tabla = at.dataframe[0].value  # pasó por Arrow al mostrarse
    assert tabla["h"].tolist() == ["2", "∞", "0"]


def test_a_estrella_se_ofrece_solo_con_h_hacia_el_objetivo_y_se_ejecuta():
    at = nueva_app()
    elegir_archivo(at, "grafo_extendido.json")  # h declarada solo hacia H; el objetivo es H
    clave = "algoritmos::grafo_extendido.json"
    assert "A*" in at.multiselect(key=clave).options
    assert "A*" in at.multiselect(key=clave).value

    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs][-1] == "A*"
    astar_tab = at.tabs[4]
    assert [exito.value for exito in astar_tab.success] == [RUTA_A_H_DE_MENOR_COSTO]
    tabla = astar_tab.dataframe[0].value
    assert list(tabla.columns) == [
        "Iteración", "Frontera antes", "Nodo actual", "g", "h", "f", "Vecinos", "Agregados",
        "Frontera después", "Visitados",
    ]
    assert tabla["g"].tolist() == [0.0, 5.0, 7.0, 9.0]
    assert tabla["f"].tolist() == [8.0, 9.0, 9.0, 9.0]
    assert tabla["Frontera después"].tolist()[0] == "[(9, C), (12, B)]"
    cifras = valores(astar_tab.markdown)
    assert "**Costo:** 9 · **Expansiones:** 4 · **Generados:** 6" in cifras
    assert "**Orden de expansión:** A → C → F → H" in cifras

    # Con otro objetivo (G) la h declarada no sirve: A* deja de ofrecerse (y de tener pestaña).
    at.selectbox(key="objetivo::grafo_extendido.json").select("G").run()
    assert not at.exception
    assert "A*" not in at.multiselect(key=clave).options
    assert "A*" not in at.multiselect(key=clave).value
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert "A*" not in [pestana.label for pestana in at.tabs]


def test_a_estrella_corre_en_el_laberinto_de_clase():
    at = nueva_app()
    elegir_archivo(at, "laberinto_clase.json")
    assert "A*" in at.multiselect(key="algoritmos::laberinto_clase.json").options  # Manhattan
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    astar_tab = at.tabs[4]
    (ruta,) = [exito.value for exito in astar_tab.success]
    assert ruta.startswith("Ruta: (0, 0) → ") and ruta.endswith(" → (9, 11)")
    assert any(cifras.startswith("**Costo:** 26 · ") for cifras in valores(astar_tab.markdown))
    assert list(astar_tab.dataframe[0].value.columns)[3:6] == ["g", "h", "f"]


GRAFO_CON_REAPERTURA = (
    '{"tipo": "grafo", "dirigido": true,'
    ' "grafo": {"S": {"A": 4, "B": 1}, "A": {"G": 6}, "B": {"A": 1}, "G": {}},'
    ' "heuristica": {"objetivo": "G", "valores": {"S": 5, "A": 0, "B": 7, "G": 0}}}'
)


def test_a_estrella_reabre_un_nodo_y_la_app_lo_muestra_en_la_nota_y_en_la_tabla():
    at = nueva_app({"reapertura.json": cargar_texto(GRAFO_CON_REAPERTURA)})
    elegir_archivo(at, "reapertura.json")
    elegir_nodos(at, "reapertura.json", "S", "G")
    at.multiselect(key="algoritmos::reapertura.json").set_value(["A*"]).run()
    ejecutar(at)

    assert not at.exception
    assert len(at.error) == 0
    assert valores(at.success) == ["Ruta: S → B → A → G"]
    assert "Se reabrió 1 nodo: A" in valores(at.info)
    assert "**Orden de expansión:** S → A → B → A → G" in valores(at.markdown)
    tabla = at.dataframe[0].value  # pasó por Arrow al mostrarse
    assert tabla["Nodo actual"].tolist() == ["S", "A", "B", "A", "G"]
    assert tabla["Visitados"].tolist()[3] == "[S, A, B]"  # A no se repite en visitados


def test_el_asterisco_de_a_estrella_se_escapa_en_los_mensajes_y_no_en_la_pestana(monkeypatch):
    def roto(espacio, inicio, objetivo, registrar=True):
        raise RuntimeError("falla de prueba")

    monkeypatch.setitem(ALGORITMOS, "A*", Algoritmo("A*", roto, True, True))
    at = nueva_app()
    elegir_archivo(at, "grafo_extendido.json")
    ejecutar(at)

    assert not at.exception
    assert [pestana.label for pestana in at.tabs][-1] == "A*"  # la etiqueta no lleva escape
    (error,) = at.error
    assert error.value == "No se pudo ejecutar A\\* con este archivo."


def test_un_algoritmo_que_falla_no_oculta_a_los_demas(monkeypatch):
    def roto(espacio, inicio, objetivo, registrar=True):
        raise RuntimeError("falla de prueba")

    monkeypatch.setitem(ALGORITMOS, "Roto", Algoritmo("Roto", roto, False))
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)

    assert not at.exception
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS", "Roto"]
    assert len(at.dataframe) == 3
    assert RUTA_A_H in [exito.value for exito in at.success]
    (error,) = at.error
    assert "Roto" in error.value
    assert "falla de prueba" not in error.value  # sin detalles técnicos


def test_una_grafica_que_falla_no_tumba_la_pantalla(monkeypatch):
    def falla(*args, **kwargs):
        raise ValueError("falla de dibujo")

    monkeypatch.setattr("integradora.visual.grafo.dibujar_grafo", falla)
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    ejecutar(at)

    assert not at.exception
    assert len(at.dataframe) == 3  # las tablas se muestran igual
    assert RUTA_A_H in [exito.value for exito in at.success]
    assert len(at.error) == 3  # una por algoritmo
    assert all("gráfica" in error.value for error in at.error)
    assert len(at.get("image")) == 0


def test_una_vista_previa_que_falla_no_tumba_la_pantalla(monkeypatch):
    def falla(*args, **kwargs):
        raise ValueError("falla de dibujo")

    monkeypatch.setattr("integradora.visual.laberinto.dibujar_laberinto", falla)
    at = nueva_app()
    elegir_archivo(at, "laberinto_clase.json")
    assert not at.exception
    assert len(at.error) == 1
    (boton,) = botones_ejecutar(at)
    assert not boton.disabled


def test_tabla_larga_se_trunca_con_aviso():
    abierto = ProblemaLaberinto(matriz=[[0] * 30 for _ in range(30)])  # BFS expande 900 celdas
    at = nueva_app({"abierto.json": ResultadoCarga(abierto, [])})
    elegir_archivo(at, "abierto.json")
    ejecutar(at)

    assert not at.exception
    assert len(at.error) == 0
    filas = [len(tabla.value) for tabla in at.dataframe]
    assert max(filas) == 500
    avisos = [aviso.value for aviso in at.info if "500" in aviso.value]
    assert avisos, "debe avisar que la tabla se recortó"
    assert "iteraciones" in avisos[0]


# ---------------------------------------------------------------------------
# Ruling N: nombres hostiles de punta a punta
# ---------------------------------------------------------------------------

ARCHIVO_HOSTIL = "$\\a$ **b** `c` [d](http://e).json"
INCIDENCIA_HOSTIL = Incidencia(
    "advertencia", "$\\loc$", "**cuidado** _x_ [l](http://y)", "<b>sugerencia</b>"
)
PROHIBIDOS_SIN_ESCAPAR = [
    "$\\foo$", "**x**", "_a_", "[a](http://x)", "$\\a$", "**b**", "[d](http://e)",
    "$\\loc$", "**cuidado**", "_x_", "[l](http://y)", "<b>",
]


def carga_hostil() -> ResultadoCarga:
    adyacencia = {
        "$\\foo$": {"**x**": 1.0},
        "**x**": {"_a_": 1.0},
        "_a_": {"[a](http://x)": 1.0},
        "[a](http://x)": {},
    }
    problema = ProblemaGrafo(adyacencia=adyacencia, dirigido=True, ponderado=False, tipo="grafo")
    return ResultadoCarga(problema, [INCIDENCIA_HOSTIL])


def test_nombres_hostiles_se_muestran_literales_de_punta_a_punta():
    at = nueva_app({ARCHIVO_HOSTIL: carga_hostil()})
    elegir_archivo(at, ARCHIVO_HOSTIL)
    assert not at.exception
    elegir_nodos(at, ARCHIVO_HOSTIL, "$\\foo$", "[a](http://x)")
    ejecutar(at)

    assert not at.exception
    assert len(at.error) == 0  # ni errores de carga ni "no se pudo dibujar"
    assert len(at.dataframe) == 3
    assert len(at.get("image")) == 3
    assert r"Ruta: \$\\foo\$ → \*\*x\*\* → \_a\_ → \[a\](http\://x)" in [
        exito.value for exito in at.success
    ]
    for texto in textos_markdown(at):
        for prohibido in PROHIBIDOS_SIN_ESCAPAR:
            assert prohibido not in texto, (prohibido, texto)


def test_nombres_hostiles_con_inicio_igual_al_objetivo():
    at = nueva_app({ARCHIVO_HOSTIL: carga_hostil()})
    elegir_archivo(at, ARCHIVO_HOSTIL)
    assert any("Falta elegir" in error.value for error in at.error)
    elegir_nodos(at, ARCHIVO_HOSTIL, "$\\foo$", "$\\foo$")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    for texto in textos_markdown(at):
        for prohibido in PROHIBIDOS_SIN_ESCAPAR:
            assert prohibido not in texto, (prohibido, texto)


def test_una_pared_con_nombre_de_archivo_hostil_no_rompe():
    problema = ProblemaLaberinto(matriz=[[0, 1], [0, 0]], inicio=(0, 1), objetivo=(1, 1))
    at = nueva_app({ARCHIVO_HOSTIL: ResultadoCarga(problema, [INCIDENCIA_HOSTIL])})
    elegir_archivo(at, ARCHIVO_HOSTIL)
    assert not at.exception
    assert any("pared" in error.value for error in at.error)
    for texto in textos_markdown(at):
        for prohibido in PROHIBIDOS_SIN_ESCAPAR:
            assert prohibido not in texto, (prohibido, texto)


# ---------------------------------------------------------------------------
# Todos los ejemplos: la demo con archivos que nadie ha visto
# ---------------------------------------------------------------------------

EJEMPLOS = listar_ejemplos()
EJEMPLOS_DE_BUSQUEDA = [
    nombre for nombre in EJEMPLOS
    if isinstance(cargar_ejemplo(nombre).problema, (ProblemaGrafo, ProblemaLaberinto))
]


def extremos_validos(problema):
    """Inicio y objetivo válidos: los del archivo o, si faltan, los primeros y últimos estados."""
    estados = crear_espacio(problema).estados()
    return problema.inicio or estados[0], problema.objetivo or estados[-1]


def algoritmos_ofrecidos(problema, objetivo) -> list[str]:
    """Lo que la app ofrece para este problema y este objetivo, con la función de la app."""
    modulo = cargar_app_sin_ejecutar()
    return modulo["opciones_de_algoritmos"](
        crear_espacio(problema), objetivo, modulo["tiene_costos_negativos"](problema)
    )


def test_hay_ejemplos_de_grafo_y_de_laberinto():
    tipos = {type(cargar_ejemplo(nombre).problema) for nombre in EJEMPLOS_DE_BUSQUEDA}
    assert tipos == {ProblemaGrafo, ProblemaLaberinto}


@pytest.mark.parametrize("ejemplo", EJEMPLOS)
def test_cada_ejemplo_se_ejecuta_sin_errores(ejemplo):
    problema = cargar_ejemplo(ejemplo).problema
    at = nueva_app()
    elegir_archivo(at, ejemplo)
    if isinstance(problema, ProblemaOptimizacion):
        assert not at.exception
        assert len(at.error) == 0
        return
    if isinstance(problema, ProblemaGrafo):
        inicio, objetivo = extremos_validos(problema)
        elegir_nodos(at, ejemplo, inicio, objetivo)
    ejecutar(at)

    # Los que la app ofrece (todos marcados al principio): Greedy y A* solo si hay h(n) hacia el
    # objetivo, y un grafo con una arista negativa no ofrece UCS, Greedy ni A*.
    objetivo = extremos_validos(problema)[1]
    ofrecidos = algoritmos_ofrecidos(problema, objetivo)
    con_negativos = isinstance(problema, ProblemaGrafo) and problema.tiene_costos_negativos
    con_h = crear_espacio(problema).tiene_heuristica(objetivo)
    assert "BFS" in ofrecidos and "DFS" in ofrecidos
    assert ("UCS" in ofrecidos) == (not con_negativos)
    assert ("Greedy" in ofrecidos) == ("A*" in ofrecidos) == (con_h and not con_negativos)
    assert not at.exception
    assert len(at.error) == 0
    assert len(at.dataframe) == len(ofrecidos)
    assert [pestana.label for pestana in at.tabs] == ofrecidos
    assert len(at.success) >= 1


def _puede_correr(ejemplo: str, algoritmo: str) -> bool:
    """El algoritmo no necesita h(n), o el ejemplo la tiene hacia el objetivo de la prueba.

    Un algoritmo que necesita h(n) lanza ``ValueError`` si no la hay: la app no lo ofrece.
    """
    if not ALGORITMOS[algoritmo].requiere_heuristica:
        return True
    problema = cargar_ejemplo(ejemplo).problema
    return crear_espacio(problema).tiene_heuristica(extremos_validos(problema)[1])


PARES_EJEMPLO_ALGORITMO = [
    (ejemplo, algoritmo)
    for ejemplo in EJEMPLOS_DE_BUSQUEDA
    for algoritmo in ALGORITMOS
    if _puede_correr(ejemplo, algoritmo)
]


def test_los_algoritmos_con_h_estan_entre_los_pares_serializados_con_arrow():
    # Con h hacia el objetivo (grafo_extendido.json y los laberintos) Greedy y A* sí se prueban;
    # en los grafos sin h no se ofrecen y por eso no entran.
    for algoritmo in ("Greedy", "A*"):
        assert ("grafo_extendido.json", algoritmo) in PARES_EJEMPLO_ALGORITMO
        assert ("laberinto_clase.json", algoritmo) in PARES_EJEMPLO_ALGORITMO
        assert ("laberinto_notas.json", algoritmo) in PARES_EJEMPLO_ALGORITMO
        assert ("grafo_costos.json", algoritmo) not in PARES_EJEMPLO_ALGORITMO
    assert all(
        (ejemplo, algoritmo) in PARES_EJEMPLO_ALGORITMO
        for ejemplo in EJEMPLOS_DE_BUSQUEDA
        for algoritmo in ("BFS", "DFS", "UCS")
    )


@pytest.mark.parametrize("ejemplo, algoritmo", PARES_EJEMPLO_ALGORITMO)
def test_la_tabla_de_cada_ejemplo_y_algoritmo_se_serializa_con_arrow(ejemplo, algoritmo):
    """``st.dataframe`` pasa por Arrow: una columna de tipos mezclados daría ArrowInvalid."""
    problema = cargar_ejemplo(ejemplo).problema
    espacio = crear_espacio(problema)
    inicio, objetivo = extremos_validos(problema)
    resultado = ALGORITMOS[algoritmo].funcion(espacio, inicio, objetivo)
    tabla, _ = pasos_a_dataframe(resultado, espacio, max_filas=500)
    assert len(tabla) > 0
    pa.Table.from_pandas(tabla)  # no debe lanzar


# ---------------------------------------------------------------------------
# Notas acotadas: UCS genera una "Entrada ignorada" por cada nodo que mejora, y su número
# crece con la entrada (un grafo denso de 2000 nodos daba unas 1300 cajas de aviso)
# ---------------------------------------------------------------------------

MAX_IGNORADAS_VISIBLES = 5


def grafo_con_entradas_obsoletas(pares: int) -> ProblemaGrafo:
    """``A`` llega a cada ``B{i}`` con costo 10 y por ``C{i}`` con costo 2: ``pares`` obsoletas.

    ``Z`` se alcanza desde ``A`` con costo 100 (la ruta existe) y ``Y`` no se alcanza desde
    ninguna parte (no existe ruta). UCS extrae las ``pares`` entradas con costo 10 antes de
    llegar a ``Z`` o de agotar la cola.
    """
    adyacencia: dict[str, dict[str, float]] = {"A": {"Z": 100.0}, "Z": {}, "Y": {}}
    for i in range(pares):
        adyacencia["A"][f"B{i}"] = 10.0
        adyacencia["A"][f"C{i}"] = 1.0
        adyacencia[f"C{i}"] = {f"B{i}": 1.0}
        adyacencia[f"B{i}"] = {}
    return ProblemaGrafo(adyacencia=adyacencia, dirigido=True, ponderado=True, tipo="grafo")


def correr_ucs_en_la_app(problema: ProblemaGrafo, objetivo: str) -> AppTest:
    at = nueva_app({"obsoletas.json": ResultadoCarga(problema, [])})
    elegir_archivo(at, "obsoletas.json")
    at.multiselect(key="algoritmos::obsoletas.json").set_value(["UCS"]).run()
    elegir_nodos(at, "obsoletas.json", "A", objetivo)
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    return at


def valores(elementos) -> list[str]:
    return [elemento.value for elemento in elementos]


def ignoradas_en(elementos) -> list[str]:
    return [v for v in valores(elementos) if v.startswith(PREFIJO_ENTRADA_IGNORADA)]


@pytest.mark.parametrize("pares", [30, 150])
def test_con_ruta_las_entradas_ignoradas_se_acotan_y_se_cuenta_el_resto(pares):
    problema = grafo_con_entradas_obsoletas(pares)
    notas = ucs(crear_espacio(problema), "A", "Z").notas
    assert len(notas) == pares  # el algoritmo sí genera todas las notas

    at = correr_ucs_en_la_app(problema, "Z")
    assert valores(at.success) == ["Ruta: A → Z"]
    assert len(at.warning) == 0
    assert ignoradas_en(at.info) == notas[:MAX_IGNORADAS_VISIBLES]
    assert f"… y {pares - MAX_IGNORADAS_VISIBLES} entradas ignoradas más" in valores(at.caption)
    # En total, un puñado de cajas de aviso, no una por nota.
    assert len(at.info) + len(at.warning) <= MAX_IGNORADAS_VISIBLES + 2


@pytest.mark.parametrize("pares", [30, 150])
def test_sin_ruta_las_entradas_ignoradas_tambien_se_acotan(pares):
    problema = grafo_con_entradas_obsoletas(pares)
    notas = ucs(crear_espacio(problema), "A", "Y").notas
    assert notas[-1] == NOTA_SIN_RUTA and len(notas) == pares + 1

    at = correr_ucs_en_la_app(problema, "Y")
    assert len(at.success) == 0
    # La rama sin ruta conserva su propio aviso (nivel de advertencia)...
    assert any("No existe ruta" in aviso for aviso in valores(at.warning))
    # ...y las entradas ignoradas van al mismo nivel que con ruta: informativas y acotadas.
    assert ignoradas_en(at.warning) == []
    assert ignoradas_en(at.info) == notas[:MAX_IGNORADAS_VISIBLES]
    assert f"… y {pares - MAX_IGNORADAS_VISIBLES} entradas ignoradas más" in valores(at.caption)
    assert len(at.info) + len(at.warning) <= MAX_IGNORADAS_VISIBLES + 2


def test_el_resto_de_entradas_ignoradas_en_singular():
    at = correr_ucs_en_la_app(grafo_con_entradas_obsoletas(MAX_IGNORADAS_VISIBLES + 1), "Z")
    assert len(ignoradas_en(at.info)) == MAX_IGNORADAS_VISIBLES
    assert "… y 1 entrada ignorada más" in valores(at.caption)


@pytest.mark.parametrize("pares", [1, MAX_IGNORADAS_VISIBLES])
@pytest.mark.parametrize("objetivo", ["Z", "Y"])
def test_con_cinco_o_menos_entradas_ignoradas_se_muestran_todas_sin_resto(pares, objetivo):
    problema = grafo_con_entradas_obsoletas(pares)
    notas = ucs(crear_espacio(problema), "A", objetivo).notas
    at = correr_ucs_en_la_app(problema, objetivo)
    assert ignoradas_en(at.info) == [n for n in notas if n.startswith(PREFIJO_ENTRADA_IGNORADA)]
    assert len(ignoradas_en(at.info)) == pares
    assert not any("ignoradas más" in c or "ignorada más" in c for c in valores(at.caption))


def test_las_entradas_ignoradas_se_muestran_escapadas():
    # Un nombre de nodo con signos de markdown no debe interpretarse en la nota acotada.
    adyacencia = {
        "A": {"*x*": 10.0, "C": 1.0, "Z": 100.0},
        "C": {"*x*": 1.0},
        "*x*": {},
        "Z": {},
    }
    problema = ProblemaGrafo(adyacencia=adyacencia, dirigido=True, ponderado=True, tipo="grafo")
    at = correr_ucs_en_la_app(problema, "Z")
    (nota,) = ignoradas_en(at.info)
    assert nota == "Entrada ignorada: \\*x\\* con costo 10"
    assert desescapar(nota) == "Entrada ignorada: *x* con costo 10"


# --- la nota del tope de pasos, en las dos ramas ---


def _con_tope(monkeypatch, tope: int) -> None:
    monkeypatch.setattr("integradora.busqueda.resultado.MAX_PASOS_REGISTRADOS", tope)


def test_la_nota_del_tope_se_muestra_como_aviso_informativo_con_ruta(monkeypatch):
    _con_tope(monkeypatch, 3)
    abierto = ProblemaLaberinto(matriz=[[0] * 6 for _ in range(6)])
    at = nueva_app({"abierto.json": ResultadoCarga(abierto, [])})
    elegir_archivo(at, "abierto.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    avisos = [v for v in valores(at.info) if v.startswith(PREFIJO_TOPE_DE_PASOS)]
    assert len(avisos) == len(ALGORITMOS)  # una por algoritmo
    assert all("primeros 3 pasos" in aviso for aviso in avisos)
    assert all("el algoritmo corrió completo." in aviso for aviso in avisos)
    assert [len(tabla.value) for tabla in at.dataframe] == [3] * len(ALGORITMOS)
    assert len(at.success) == len(ALGORITMOS)  # el resultado no cambia: todas encontraron ruta
    assert not [v for v in valores(at.warning) if v.startswith(PREFIJO_TOPE_DE_PASOS)]


def test_la_nota_del_tope_sin_ruta_es_informativa_y_va_antes_que_las_ignoradas(monkeypatch):
    _con_tope(monkeypatch, 2)
    problema = grafo_con_entradas_obsoletas(8)
    at = correr_ucs_en_la_app(problema, "Y")
    infos = valores(at.info)
    (posicion,) = [i for i, v in enumerate(infos) if v.startswith(PREFIJO_TOPE_DE_PASOS)]
    primera_ignorada = next(
        i for i, v in enumerate(infos) if v.startswith(PREFIJO_ENTRADA_IGNORADA)
    )
    assert posicion < primera_ignorada
    assert any("No existe ruta" in aviso for aviso in valores(at.warning))
    assert not [v for v in valores(at.warning) if v.startswith(PREFIJO_TOPE_DE_PASOS)]
    assert "… y 3 entradas ignoradas más" in valores(at.caption)


def test_las_notas_que_no_son_entradas_ignoradas_siguen_todas_visibles(monkeypatch):
    # BFS y DFS llevan la nota de costos (grafo ponderado) además de la del tope.
    _con_tope(monkeypatch, 2)
    at = nueva_app()
    elegir_archivo(at, "grafo_costos.json")
    elegir_nodos(at, "grafo_costos.json", "A", "H")
    ejecutar(at)
    assert not at.exception
    infos = valores(at.info)
    assert "BFS minimiza pasos, no costo" in infos
    assert "DFS no minimiza costo" in infos
    assert len([v for v in infos if v.startswith(PREFIJO_TOPE_DE_PASOS)]) == 3
    assert "Entrada ignorada: E con costo 9" in infos  # las de UCS, menos de cinco: todas
    assert "Entrada ignorada: G con costo 9" in infos
