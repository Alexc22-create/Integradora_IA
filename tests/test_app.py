"""Pruebas de la interfaz Streamlit (``app.py``) con ``AppTest``.

``app.py`` llama a ``main()`` a nivel de módulo, así que no se puede importar sin
ejecutarla: las pruebas de funciones sueltas (``markdown_seguro``, ``nombre_unico``...)
cargan el módulo con ``cargar_app_sin_ejecutar``, que le quita esa llamada final.
Todo lo demás se prueba de punta a punta con ``AppTest.from_file``.

Un error inesperado de la app se muestra como ``st.error`` y no como excepción, así
que las pruebas del camino feliz exigen también ``len(at.error) == 0``.
"""
import ast
import dataclasses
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
from integradora.comparativa.explicacion import explicar
from integradora.comparativa.tabla import COLUMNAS
from integradora.datos.cargador import cargar_ejemplo, cargar_texto, listar_ejemplos
from integradora.datos.modelos import (
    Incidencia,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ProblemaPaisaje,
    ResultadoCarga,
)
from integradora.experto.hechos import OPCIONES_META, analizar
from integradora.experto.motor import PRIORIDADES
from integradora.experto.reglas import REGLAS, describir_efecto
from tests.utiles import EJEMPLOS_DE_BUSQUEDA, ejemplos_validos, extremos_validos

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


# --- el flujo del sistema experto: preguntas, recomendación y resultados ---

PESTANA_COMPARATIVA = "Comparación"
ETIQUETA_DE_LA_EXPLICACION = "Por qué ocurrió (reglas del sistema experto)"


def roto(espacio, inicio, objetivo, registrar=True):
    """Un algoritmo que siempre falla, para registrarlo en lugar de uno que sí se ofrece."""
    raise RuntimeError("falla de prueba")


def abrir(
    archivo: str,
    inicio: str | None = None,
    objetivo: str | None = None,
    archivos: dict[str, ResultadoCarga] | None = None,
) -> AppTest:
    """App con ``archivo`` elegido y, si se dan, su inicio y su objetivo."""
    at = nueva_app(archivos)
    elegir_archivo(at, archivo)
    if inicio is not None:
        elegir_nodos(at, archivo, inicio, objetivo)
    return at


def responder(
    at: AppTest,
    archivo: str,
    *,
    meta: str | None = None,
    prioridad: str | None = None,
    usar_heuristica: bool | None = None,
) -> AppTest:
    """Contesta las preguntas (los valores son los códigos del motor) y recarga una sola vez."""
    if meta is not None:
        at.radio(key=f"meta::{archivo}").set_value(meta)
    if prioridad is not None:
        at.radio(key=f"prioridad::{archivo}").set_value(prioridad)
    if usar_heuristica is not None:
        at.checkbox(key=f"usar_heuristica::{archivo}").set_value(usar_heuristica)
    return at.run()


def elegir_solo(at: AppTest, archivo: str, algoritmos: list[str]) -> AppTest:
    at.multiselect(key=f"algoritmos::{archivo}").set_value(algoritmos)
    return at.run()


def elegir_todos(at: AppTest, archivo: str) -> AppTest:
    """Marca todos los algoritmos que ofrece la lista (por defecto solo van los recomendados)."""
    return elegir_solo(at, archivo, list(at.multiselect(key=f"algoritmos::{archivo}").options))


def algoritmos_marcados(at: AppTest, archivo: str) -> list[str]:
    return list(at.multiselect(key=f"algoritmos::{archivo}").value)


def tablas_de_pasos(at: AppTest) -> list:
    """Las tablas de iteraciones de los algoritmos, sin la tabla de la comparativa."""
    return [tabla for tabla in at.dataframe if "Algoritmo" not in tabla.value.columns]


def pestana(at: AppTest, etiqueta: str):
    (encontrada,) = [tab for tab in at.tabs if tab.label == etiqueta]
    return encontrada


def explicacion_mostrada(at: AppTest) -> list[str]:
    """Los párrafos del expansor con la explicación de la pestaña Comparación."""
    (expansor,) = [
        e for e in pestana(at, PESTANA_COMPARATIVA).expander if e.label == ETIQUETA_DE_LA_EXPLICACION
    ]
    return valores(expansor.markdown)


def etiquetas_de_pestanas(at: AppTest) -> list[str]:
    return [tab.label for tab in at.tabs]


def texto_del_grupo(at: AppTest, titulo: str) -> str | None:
    """El markdown de un grupo de la recomendación ("Recomendados", "Compatibles"...)."""
    for elemento in at.markdown:
        if elemento.value.startswith(f"**{titulo}**"):
            return elemento.value
    return None


def excluidos_mostrados(at: AppTest) -> dict[str, str]:
    """``{algoritmo: razón}`` del grupo "Excluidos", tal como se ve (sin los escapes)."""
    texto = texto_del_grupo(at, "Excluidos")
    if texto is None:
        return {}
    lineas = [linea[2:] for linea in texto.splitlines() if linea.startswith("- ")]
    pares = [linea.split(": ", 1) for linea in lineas]
    return {desescapar(nombre): desescapar(razon) for nombre, razon in pares}


def nombres_del_grupo(at: AppTest, titulo: str) -> list[str]:
    """Los algoritmos de un grupo de la recomendación, en el orden en que se muestran."""
    texto = texto_del_grupo(at, titulo)
    if texto is None:
        return []
    return [desescapar(linea[2:]) for linea in texto.splitlines() if linea.startswith("- ")]


def orden_de_la_pantalla(at: AppTest) -> list[str]:
    """Los bloques del flujo (``tipo:clave`` o ``subheader:texto``), en el orden de la pantalla.

    Recorre el árbol en profundidad, así que lo que está dentro de un contenedor, de una
    columna o de un expander queda en su sitio.
    """
    def recorrer(bloque) -> list[str]:
        marcas = []
        for hijo in bloque.children.values():
            tipo = getattr(hijo, "type", None)
            if tipo == "subheader":
                marcas.append(f"subheader:{hijo.value}")
            elif tipo in ("selectbox", "number_input", "checkbox", "radio", "multiselect"):
                marcas.append(f"{tipo}:{hijo.key}")
            elif tipo == "button":
                marcas.append(f"button:{hijo.label}")
            marcas.extend(recorrer(hijo) if hasattr(hijo, "children") else [])
        return marcas

    return recorrer(at.main)


def reglas_mostradas(at: AppTest) -> list[str]:
    """El markdown de cada regla del expander "Reglas activadas" (sin los escapes)."""
    (expansor,) = [e for e in at.expander if e.label == "Reglas activadas"]
    return [desescapar(elemento.value) for elemento in expansor.markdown]


# ---------------------------------------------------------------------------
# Las cuatro pruebas del brief
# ---------------------------------------------------------------------------

def test_ejemplo_grafo_ejecuta_bfs_y_dfs():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    elegir_todos(at, "grafo_lista.json")  # por defecto solo va el recomendado (BFS)
    ejecutar(at)

    assert not at.exception
    assert len(at.error) == 0
    assert RUTA_A_H in [exito.value for exito in at.success]
    assert len(at.dataframe) >= 2
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS", PESTANA_COMPARATIVA]


def test_cambio_de_archivo_no_arrastra_estado():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    elegir_todos(at, "grafo_lista.json")
    ejecutar(at)
    assert len(tablas_de_pasos(at)) == 3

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
        (
            "laberinto_8_movimientos.json",
            "Laberinto de 5 filas por 5 columnas, con 8 movimientos (recto 1, diagonal 1.5).",
        ),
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

    assert at.multiselect(key="algoritmos::laberinto_notas.json").options == list(ALGORITMOS)
    elegir_todos(at, "laberinto_notas.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert any(exito.value.startswith("Ruta: (0, 0) → ") for exito in at.success)
    # un laberinto ofrece todos, Greedy incluido
    assert len(tablas_de_pasos(at)) == len(ALGORITMOS)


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
    elegir_todos(at, "laberinto_clase.json")
    ejecutar(at)
    # vista previa + una gráfica por algoritmo + las gráficas de desempeño de la comparación
    assert len(at.get("image")) == 1 + len(ALGORITMOS) + 1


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
    carga = cargar_texto('{"A": ["B", "B"], "B": []}')  # vecino repetido: advertencia
    assert carga.ok and any(i.severidad == "advertencia" for i in carga.incidencias)
    at = nueva_app({"aviso.json": carga})
    elegir_archivo(at, "aviso.json")
    assert any("B" in aviso.value for aviso in at.warning)
    elegir_nodos(at, "aviso.json", "A", "B")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert "Ruta: A → B" in [exito.value for exito in at.success]


def test_paisaje_discreto_se_describe_y_no_rompe_la_pantalla():
    at = nueva_app()
    elegir_archivo(at, "optimizacion_paisaje.json")
    assert not at.exception and len(at.error) == 0
    assert any(
        "Paisaje discreto de 11 estados" in caption.value and "paso 1" in caption.value
        for caption in at.caption
    )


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
    elegir_todos(at, "grafo_lista.json")
    ejecutar(at)

    ultima = at.session_state["ultima_ejecucion"]
    assert set(ultima) == {"archivo", "firma", "resultados", "inferencia"}
    assert ultima["archivo"] == "grafo_lista.json"
    # inicio, objetivo, algoritmos, las respuestas (meta, prioridad, usar la heurística) y los
    # ajustes del problema (aquí la dirección: el archivo no la declara y se detectó no dirigido)
    assert ultima["firma"] == (
        "A", "H", ("BFS", "DFS", "UCS"), "menor_costo", "garantia", True, False
    )
    # La inferencia con la que se recomendó, para explicar la comparativa con sus reglas.
    assert ultima["inferencia"].recomendados == ["BFS"]
    assert ultima["inferencia"].hechos["meta"] == "menor_costo"
    assert list(ultima["resultados"]) == ["BFS", "DFS", "UCS"]
    assert ultima["resultados"]["BFS"].ruta == ["A", "B", "E", "H"]


def test_los_resultados_sobreviven_a_otro_rerun_y_no_se_muestran_obsoletos():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    elegir_todos(at, "grafo_lista.json")
    ejecutar(at)
    assert len(tablas_de_pasos(at)) == 3

    at.run()  # un rerun cualquiera (lo que causaría otro widget)
    assert not at.exception
    assert len(tablas_de_pasos(at)) == 3
    assert RUTA_A_H in [exito.value for exito in at.success]

    at.selectbox(key="objetivo::grafo_lista.json").select("G").run()  # firma distinta
    assert len(at.dataframe) == 0
    assert len(at.success) == 0
    assert len(at.error) == 0

    at.selectbox(key="objetivo::grafo_lista.json").select("H").run()  # vuelve a coincidir
    assert len(tablas_de_pasos(at)) == 3

    at.multiselect(key="algoritmos::grafo_lista.json").unselect("DFS").run()  # otra firma
    assert len(at.dataframe) == 0


def test_ejecutar_sobrescribe_el_hueco():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    elegir_todos(at, "grafo_lista.json")
    ejecutar(at)
    elegir_nodos(at, "grafo_lista.json", "A", "G")
    assert len(at.dataframe) == 0
    ejecutar(at)

    assert at.session_state["ultima_ejecucion"]["firma"] == (
        "A", "G", ("BFS", "DFS", "UCS"), "menor_costo", "garantia", True, False
    )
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
    elegir_todos(at, "grafo_lista.json")
    ejecutar(at)
    assert len(tablas_de_pasos(at)) == 3
    assert at.session_state["ultima_ejecucion"]["firma"] == (
        "A", "H", ("BFS", "DFS", "UCS"), "menor_costo", "garantia", True, False
    )

    elegir_archivo(at, "grafo_costos.json")  # también tiene los nodos A..H
    elegir_nodos(at, "grafo_costos.json", "A", "H")
    elegir_todos(at, "grafo_costos.json")
    # Mismos nodos, algoritmos y respuestas que la corrida anterior: solo cambia el archivo.
    assert algoritmos_marcados(at, "grafo_costos.json") == ["BFS", "DFS", "UCS"]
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
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", PESTANA_COMPARATIVA]
    assert len(tablas_de_pasos(at)) == 2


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
    elegir_todos(at, "arbol_dirigido.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert len(at.success) == 0
    assert any("No existe ruta" in aviso.value for aviso in at.warning)
    assert len(tablas_de_pasos(at)) == 3
    # La comparativa también lo cuenta: nadie encontró ruta, y la tabla lo dice sin errores.
    tabla = pestana(at, PESTANA_COMPARATIVA).dataframe[0].value
    assert tabla["¿Encontró ruta?"].tolist() == ["No", "No", "No"]
    assert any("no existe ruta" in texto for texto in valores(pestana(at, PESTANA_COMPARATIVA).markdown))


def test_inicio_igual_al_objetivo_se_ejecuta():
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "C", "C")
    ejecutar(at)
    assert not at.exception
    assert "Ruta: C" in [exito.value for exito in at.success]


def test_las_opciones_de_algoritmos_siguen_al_objetivo(monkeypatch):
    # Un algoritmo registrado que el sistema experto no conoce no se ofrece: las opciones son lo
    # que el motor da por compatible y además se puede ejecutar.
    monkeypatch.setitem(ALGORITMOS, "Heur", Algoritmo("Heur", bfs, True))
    at = nueva_app()
    elegir_archivo(at, "grafo_extendido.json")  # h declarada solo hacia H
    clave = "algoritmos::grafo_extendido.json"
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS", "Greedy", "A*"]
    # por defecto, los recomendados (menor costo con garantía)
    assert at.multiselect(key=clave).value == ["UCS", "A*"]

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
    # Con costos negativos nadie garantiza el menor costo: no hay recomendados y no va marcado nada.
    assert at.multiselect(key=clave).value == []
    # El aviso del validador explica por qué (el archivo se carga igual).
    assert any("costo negativo" in aviso.value for aviso in at.warning)
    assert any("se excluyen UCS" in aviso.value for aviso in at.warning)

    elegir_todos(at, "negativo.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", PESTANA_COMPARATIVA]
    assert len(tablas_de_pasos(at)) == 2
    assert at.session_state["ultima_ejecucion"]["firma"] == (
        "A", "C", ("BFS", "DFS"), "menor_costo", "garantia", True, True
    )

    # Cambiar el objetivo no devuelve UCS mientras el grafo siga teniendo la arista negativa.
    at.selectbox(key="objetivo::negativo.json").select("B").run()
    assert not at.exception
    assert at.multiselect(key=clave).options == ["BFS", "DFS"]


def test_un_grafo_sin_costos_negativos_ofrece_ucs_y_lo_ejecuta():
    at = nueva_app()
    elegir_archivo(at, "grafo_costos.json")
    elegir_nodos(at, "grafo_costos.json", "A", "H")
    assert at.multiselect(key="algoritmos::grafo_costos.json").options == ["BFS", "DFS", "UCS"]
    assert algoritmos_marcados(at, "grafo_costos.json") == ["UCS"]  # el recomendado

    elegir_todos(at, "grafo_costos.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS", PESTANA_COMPARATIVA]
    assert RUTA_A_H_DE_MENOR_COSTO in [exito.value for exito in at.success]
    # Las entradas obsoletas de UCS se avisan como notas de su pestaña.
    notas = [aviso.value for aviso in at.info]
    assert "Entrada ignorada: E con costo 9" in notas
    assert "Entrada ignorada: G con costo 9" in notas
    tabla_ucs = at.dataframe[2].value
    assert list(tabla_ucs.columns) == [
        "Paso",
        "Frontera (g, nodo)",
        "Nodo extraído",
        "Padre",
        "g",
        "Vecinos con nuevo costo",
        "Actualización de costos y padres",
        "Mejores costos",
    ]
    assert "E: 9 → 6 (padre B → C), F: 7 (padre C)" in tabla_ucs[
        "Actualización de costos y padres"
    ].tolist()


def test_greedy_se_ofrece_solo_con_h_hacia_el_objetivo_y_se_ejecuta():
    at = nueva_app()
    elegir_archivo(at, "grafo_extendido.json")  # h declarada solo hacia H; el objetivo es H
    clave = "algoritmos::grafo_extendido.json"
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS", "Greedy", "A*"]
    assert at.multiselect(key=clave).value == ["UCS", "A*"]  # los recomendados; Greedy no

    elegir_todos(at, "grafo_extendido.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == [*ALGORITMOS, PESTANA_COMPARATIVA]
    greedy_tab = at.tabs[3]
    assert [exito.value for exito in greedy_tab.success] == [RUTA_A_H_DE_MENOR_COSTO]
    tabla = greedy_tab.dataframe[0].value
    assert list(tabla.columns) == [
        "Paso", "Frontera antes", "Nodo expandido", "Padre", "h", "Vecinos", "Agregados",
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
    elegir_todos(at, "grafo_extendido.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS", PESTANA_COMPARATIVA]


def test_greedy_corre_en_el_laberinto_de_clase():
    at = nueva_app()
    elegir_archivo(at, "laberinto_clase.json")
    clave = "algoritmos::laberinto_clase.json"
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS", "Greedy", "A*"]  # Manhattan siempre
    elegir_todos(at, "laberinto_clase.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    greedy_tab = at.tabs[3]
    (ruta,) = [exito.value for exito in greedy_tab.success]
    assert ruta.startswith("Ruta: (0, 0) → ") and ruta.endswith(" → (9, 11)")
    assert list(greedy_tab.dataframe[0].value.columns)[3:5] == ["Padre", "h"]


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
    # El sistema experto da la misma razón: los costos negativos, no la falta de h(n).
    excluidos = excluidos_mostrados(at)
    assert set(excluidos) == {"UCS", "Greedy", "A*"}
    assert not any(SIN_H in razon for razon in excluidos.values())
    elegir_todos(at, "negativo_con_h.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", PESTANA_COMPARATIVA]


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

    elegir_todos(at, "grafo_extendido.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert [pestana.label for pestana in at.tabs][-2:] == ["A*", PESTANA_COMPARATIVA]
    astar_tab = at.tabs[4]
    assert [exito.value for exito in astar_tab.success] == [RUTA_A_H_DE_MENOR_COSTO]
    tabla = astar_tab.dataframe[0].value
    assert list(tabla.columns) == [
        "Paso", "Frontera antes", "Nodo expandido", "Padre", "g", "h", "f", "Vecinos", "Agregados",
        "Frontera después", "Visitados", "Actualización de padres",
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
    elegir_todos(at, "grafo_extendido.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    assert "A*" not in [pestana.label for pestana in at.tabs]


def test_a_estrella_corre_en_el_laberinto_de_clase():
    at = nueva_app()
    elegir_archivo(at, "laberinto_clase.json")
    assert "A*" in at.multiselect(key="algoritmos::laberinto_clase.json").options  # Manhattan
    elegir_todos(at, "laberinto_clase.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    astar_tab = at.tabs[4]
    (ruta,) = [exito.value for exito in astar_tab.success]
    assert ruta.startswith("Ruta: (0, 0) → ") and ruta.endswith(" → (9, 11)")
    assert any(cifras.startswith("**Costo:** 26 · ") for cifras in valores(astar_tab.markdown))
    assert list(astar_tab.dataframe[0].value.columns)[3:7] == ["Padre", "g", "h", "f"]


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
    assert tabla["Nodo expandido"].tolist() == ["S", "A", "B", "A", "G"]
    assert tabla["Visitados"].tolist()[3] == "[S, A, B]"  # A no se repite en visitados


def test_el_asterisco_de_a_estrella_se_escapa_en_los_mensajes_y_no_en_la_pestana(monkeypatch):
    monkeypatch.setitem(ALGORITMOS, "A*", Algoritmo("A*", roto, True, True))
    at = nueva_app()
    elegir_archivo(at, "grafo_extendido.json")
    ejecutar(at)

    assert not at.exception
    assert [pestana.label for pestana in at.tabs][-1] == "A*"  # la etiqueta no lleva escape
    (error,) = at.error
    assert error.value == "No se pudo ejecutar A\\* con este archivo."


def test_un_algoritmo_que_falla_no_oculta_a_los_demas(monkeypatch):
    # El motor solo ofrece algoritmos que conoce: se rompe uno de los que se ofrecen.
    monkeypatch.setitem(ALGORITMOS, "DFS", Algoritmo("DFS", roto, False))
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    elegir_todos(at, "grafo_lista.json")
    ejecutar(at)

    assert not at.exception
    assert [pestana.label for pestana in at.tabs] == ["BFS", "DFS", "UCS", PESTANA_COMPARATIVA]
    assert len(tablas_de_pasos(at)) == 2
    assert RUTA_A_H in [exito.value for exito in at.success]
    (error,) = at.error
    assert "DFS" in error.value
    assert "falla de prueba" not in error.value  # sin detalles técnicos
    assert error in pestana(at, "DFS").error
    # La comparativa usa solo los resultados que salieron, y sigue con su tabla y su texto.
    tabla = pestana(at, PESTANA_COMPARATIVA).dataframe[0].value
    assert tabla["Algoritmo"].tolist() == ["BFS", "UCS"]
    assert len(pestana(at, PESTANA_COMPARATIVA).markdown) >= 2
    assert at.session_state["ultima_ejecucion"]["resultados"]["DFS"] is None


def test_una_grafica_que_falla_no_tumba_la_pantalla(monkeypatch):
    def falla(*args, **kwargs):
        raise ValueError("falla de dibujo")

    monkeypatch.setattr("integradora.visual.grafo.dibujar_grafo", falla)
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    elegir_todos(at, "grafo_lista.json")
    ejecutar(at)

    assert not at.exception
    assert len(tablas_de_pasos(at)) == 3  # las tablas se muestran igual
    assert RUTA_A_H in [exito.value for exito in at.success]
    assert len(at.error) == 4  # la vista previa y una por algoritmo
    assert "vista previa" in at.error[0].value
    assert all("gráfica" in error.value for error in at.error[1:])
    # Solo queda la gráfica de desempeño de la comparación, que no usa ``dibujar_grafo``.
    assert len(at.get("image")) == 1


def test_al_elegir_un_grafo_se_ve_su_vista_previa_sin_ejecutar_nada():
    for archivo in ("grafo_lista.json", "grafo_costos.json", "arbol_dirigido.json", "grafo_extendido.json"):
        at = nueva_app()
        elegir_archivo(at, archivo)
        assert not at.exception, archivo
        assert len(at.get("image")) == 1, archivo  # el dibujo del grafo, antes de ejecutar
        assert len(at.dataframe) == 0 and len(at.tabs) == 0, archivo


def test_la_vista_previa_del_grafo_marca_el_inicio_y_el_objetivo_elegidos(monkeypatch):
    from integradora.visual import grafo as modulo_grafo

    argumentos: list = []
    original = modulo_grafo.dibujar_grafo

    def envoltura(problema, resultado=None, inicio=None, objetivo=None, paso=None):
        argumentos.append((resultado, inicio, objetivo))
        return original(problema, resultado, inicio, objetivo, paso)

    monkeypatch.setattr(modulo_grafo, "dibujar_grafo", envoltura)
    at = nueva_app()
    elegir_archivo(at, "grafo_lista.json")
    elegir_nodos(at, "grafo_lista.json", "A", "H")
    assert not at.exception and len(at.get("image")) == 1
    assert argumentos[-1] == (None, "A", "H")  # sin resultado: solo el grafo y sus extremos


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
    elegir_todos(at, ARCHIVO_HOSTIL)
    ejecutar(at)

    assert not at.exception
    assert len(at.error) == 0  # ni errores de carga ni "no se pudo dibujar"
    assert len(tablas_de_pasos(at)) == 3
    assert etiquetas_de_pestanas(at)[-1] == PESTANA_COMPARATIVA  # su texto también se revisa abajo
    assert len(at.get("image")) == 1 + 3 + 1  # vista previa, una por algoritmo y la de desempeño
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

EJEMPLOS = ejemplos_validos()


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
    if isinstance(problema, (ProblemaOptimizacion, ProblemaPaisaje)):
        assert not at.exception
        assert len(at.error) == 0
        return
    if isinstance(problema, ProblemaGrafo):
        inicio, objetivo = extremos_validos(problema)
        elegir_nodos(at, ejemplo, inicio, objetivo)
    elegir_todos(at, ejemplo)
    ejecutar(at)

    # Los que la app ofrece (aquí se marcan todos): Greedy y A* solo si hay h(n) hacia el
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
    assert len(tablas_de_pasos(at)) == len(ofrecidos)
    assert [pestana.label for pestana in at.tabs] == [*ofrecidos, PESTANA_COMPARATIVA]
    # Con ruta, cada algoritmo la muestra en un aviso verde; sin ruta (el laberinto sin salida)
    # no hay ninguno y el aviso es el de «No existe ruta».
    hay_ruta = ALGORITMOS["BFS"].funcion(crear_espacio(problema), *extremos_validos(problema)).encontrada
    assert (len(at.success) >= 1) == hay_ruta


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
    elegir_todos(at, "abierto.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    avisos = [v for v in valores(at.info) if v.startswith(PREFIJO_TOPE_DE_PASOS)]
    assert len(avisos) == len(ALGORITMOS)  # una por algoritmo
    assert all("primeros 3 pasos" in aviso for aviso in avisos)
    assert all("el algoritmo corrió completo." in aviso for aviso in avisos)
    assert [len(tabla.value) for tabla in tablas_de_pasos(at)] == [3] * len(ALGORITMOS)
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
    elegir_todos(at, "grafo_costos.json")
    ejecutar(at)
    assert not at.exception
    infos = valores(at.info)
    assert "BFS minimiza pasos, no costo" in infos
    assert "DFS no minimiza costo" in infos
    assert len([v for v in infos if v.startswith(PREFIJO_TOPE_DE_PASOS)]) == 3
    assert "Entrada ignorada: E con costo 9" in infos  # las de UCS, menos de cinco: todas
    assert "Entrada ignorada: G con costo 9" in infos


# ---------------------------------------------------------------------------
# Sistema experto y comparativa integrados (flujo del Experimento A)
#
# Los valores de los radios son los códigos del motor y las etiquetas que se ven están en
# español (``format_func``): con AppTest ``options`` da las etiquetas, y ``value`` y
# ``set_value`` usan los códigos.
# ---------------------------------------------------------------------------

SIN_H = "no hay h(n) en el JSON"
SIN_EFECTO = "(sin efecto: el algoritmo quedó excluido)"
AVISO_COSTOS_NEGATIVOS = "con costos negativos ningún algoritmo ofrece la garantía de menor costo"
AVISO_SIN_RECOMENDACION = "ninguna regla recomienda un algoritmo para esta combinación"
AL_MENOS_UNO = "Elige al menos un algoritmo"


def avisos(at: AppTest) -> list[str]:
    return [desescapar(aviso.value) for aviso in at.warning]


def test_laberinto_recomienda_bfs():
    at = abrir("laberinto_clase.json")
    responder(at, "laberinto_clase.json", meta="menor_costo")
    assert not at.exception
    assert "BFS" in algoritmos_marcados(at, "laberinto_clase.json")


def test_excluidos_muestran_razon():
    at = abrir("grafo_lista.json")
    assert not at.exception
    assert any(SIN_H in markdown.value for markdown in at.markdown)
    excluidos = excluidos_mostrados(at)
    assert set(excluidos) == {"Greedy", "A*"}
    assert all(SIN_H in razon for razon in excluidos.values())


def test_flujo_completo_extendido():
    archivo = "grafo_extendido.json"
    at = abrir(archivo, "A", "H")
    responder(at, archivo, meta="menor_costo")
    # Por defecto solo van los recomendados, y con dos o más sale la comparativa.
    assert algoritmos_marcados(at, archivo) == ["UCS", "A*"]
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert etiquetas_de_pestanas(at) == ["UCS", "A*", PESTANA_COMPARATIVA]
    assert pestana(at, PESTANA_COMPARATIVA).dataframe[0].value["Algoritmo"].tolist() == ["UCS", "A*"]

    # Con los cinco compatibles marcados, la tabla de la comparativa tiene cinco filas.
    elegir_todos(at, archivo)
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert etiquetas_de_pestanas(at) == [*ALGORITMOS, PESTANA_COMPARATIVA]
    tabla = pestana(at, PESTANA_COMPARATIVA).dataframe[0].value
    assert list(tabla.columns) == COLUMNAS
    assert tabla["Algoritmo"].tolist() == list(ALGORITMOS)
    assert len(tabla) == 5
    assert tabla["Tiempo (ms)"].notna().all()


def test_cambiar_objetivo_recalcula():
    archivo = "grafo_extendido.json"
    at = abrir(archivo)  # el archivo trae A y H, y su h es hacia H
    assert excluidos_mostrados(at) == {}

    at.selectbox(key=f"objetivo::{archivo}").select("G").run()
    assert not at.exception
    excluidos = excluidos_mostrados(at)
    assert set(excluidos) == {"Greedy", "A*"}
    assert all("otro objetivo" in razon for razon in excluidos.values())

    at.selectbox(key=f"objetivo::{archivo}").select("H").run()
    assert excluidos_mostrados(at) == {}


def test_desmarcar_heuristica():
    archivo = "grafo_extendido.json"
    at = abrir(archivo, "A", "H")
    assert at.checkbox(key=f"usar_heuristica::{archivo}").value is True
    assert excluidos_mostrados(at) == {}

    responder(at, archivo, usar_heuristica=False)
    assert not at.exception
    excluidos = excluidos_mostrados(at)
    assert set(excluidos) == {"Greedy", "A*"}
    assert all(SIN_H in razon for razon in excluidos.values())
    assert at.multiselect(key=f"algoritmos::{archivo}").options == ["BFS", "DFS", "UCS"]

    # Volver a marcarla lo devuelve todo: la casilla no cambia el archivo cargado.
    responder(at, archivo, usar_heuristica=True)
    assert excluidos_mostrados(at) == {}
    assert at.multiselect(key=f"algoritmos::{archivo}").options == list(ALGORITMOS)


def test_ejecutar_con_ceros_algoritmos():
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    elegir_solo(at, archivo, [])
    assert not at.exception
    assert any(AL_MENOS_UNO in aviso for aviso in avisos(at))
    (boton,) = botones_ejecutar(at)
    assert boton.disabled
    assert tablas_de_pasos(at) == []


# --- las preguntas ---


def test_las_preguntas_tienen_etiquetas_en_espanol_y_valores_del_motor():
    archivo = "grafo_costos.json"
    at = abrir(archivo)
    meta, prioridad = at.radio(key=f"meta::{archivo}"), at.radio(key=f"prioridad::{archivo}")
    # ``options`` son las etiquetas que se ven; ``value`` y ``set_value``, los códigos del motor.
    assert meta.options == [
        "Cualquier ruta", "La ruta con menos pasos", "La ruta de menor costo",
        "Evaluar la heurística",
    ]
    assert prioridad.options == ["Rapidez", "Garantía de ruta óptima"]
    assert (meta.value, prioridad.value) == ("menor_costo", "garantia")  # los valores por defecto
    assert meta.index == 2 and prioridad.index == 1
    assert [meta.label, prioridad.label] == [
        "¿Qué quieres resolver?", "¿Prefieres rapidez o garantía de ruta óptima?"
    ]
    # Hay una etiqueta por cada código del motor, sin repetidas.
    assert len(meta.options) == len(set(meta.options)) == len(OPCIONES_META["grafo"])
    assert len(prioridad.options) == len(set(prioridad.options)) == len(PRIORIDADES)

    responder(at, archivo, meta="menos_pasos", prioridad="velocidad")
    assert not at.exception
    assert at.radio(key=f"meta::{archivo}").value == "menos_pasos"
    assert at.radio(key=f"prioridad::{archivo}").value == "velocidad"

    # La meta de evaluar la heurística también se puede elegir, aunque el archivo no tenga h(n).
    responder(at, archivo, meta="evaluar_heuristica", prioridad="garantia")
    assert not at.exception
    assert at.radio(key=f"meta::{archivo}").value == "evaluar_heuristica"


def test_cada_archivo_tiene_sus_propias_respuestas():
    at = abrir("grafo_lista.json")
    responder(at, "grafo_lista.json", meta="ruta_cualquiera", prioridad="velocidad")
    elegir_archivo(at, "grafo_costos.json")
    assert at.radio(key="meta::grafo_costos.json").value == "menor_costo"
    assert at.radio(key="prioridad::grafo_costos.json").value == "garantia"
    assert "meta::grafo_lista.json" not in {radio.key for radio in at.radio}


def test_la_pantalla_sigue_el_orden_del_flujo():
    archivo = "grafo_extendido.json"
    at = abrir(archivo)
    ejecutar(at)
    assert orden_de_la_pantalla(at) == [
        f"selectbox:inicio::{archivo}",
        f"selectbox:objetivo::{archivo}",
        "subheader:Información detectada",
        f"checkbox:usar_heuristica::{archivo}",
        "subheader:Preguntas",
        f"radio:meta::{archivo}",
        f"radio:prioridad::{archivo}",
        "subheader:Recomendación",
        "subheader:Experimento propuesto",
        "button:Marcar los algoritmos del experimento",
        f"multiselect:algoritmos::{archivo}",
        "button:Ejecutar",
        "subheader:Resultados",
        f"selectbox:criterio::{archivo}",  # en la pestaña Comparación: se recomendaron dos o más
    ]


# --- información detectada ---


@pytest.mark.parametrize(
    "archivo, inicio, objetivo, esperado",
    [
        ("laberinto_clase.json", None, None, "costos ✘, heurística ✔, dirigido ✘"),
        ("laberinto_notas.json", None, None, "costos ✘, heurística ✔, dirigido ✘"),
        ("grafo_lista.json", "A", "H", "costos ✘, heurística ✘, dirigido ✘"),
        ("grafo_costos.json", "A", "H", "costos ✔, heurística ✘, dirigido ✘"),
        ("grafo_extendido.json", "A", "H", "costos ✔, heurística ✔, dirigido ✘"),
        ("arbol_dirigido.json", "x0", "x3", "costos ✘, heurística ✘, dirigido ✔"),
    ],
)
def test_informacion_detectada(archivo, inicio, objetivo, esperado):
    at = abrir(archivo, inicio, objetivo)
    assert not at.exception
    assert [subtitulo.value for subtitulo in at.subheader].count("Información detectada") == 1
    assert valores(at.markdown).count(esperado) == 1


def test_informacion_detectada_muestra_los_hechos_que_uso_el_motor():
    # En un laberinto ``analizar`` no ve heurística: la deriva R03, y eso es lo que se muestra.
    problema = cargar_ejemplo("laberinto_clase.json").problema
    assert analizar(problema)["heuristica_disponible"] is False
    at = abrir("laberinto_clase.json")
    ejecutar(at)
    hechos = at.session_state["ultima_ejecucion"]["inferencia"].hechos
    assert hechos["heuristica_disponible"] is True
    assert "costos ✘, heurística ✔, dirigido ✘" in valores(at.markdown)

    # Con la casilla desmarcada, la línea y el motor coinciden: sin heurística.
    archivo = "grafo_extendido.json"
    at = abrir(archivo, "A", "H")
    responder(at, archivo, usar_heuristica=False)
    assert "costos ✔, heurística ✘, dirigido ✘" in valores(at.markdown)
    assert "costos ✔, heurística ✔, dirigido ✘" not in valores(at.markdown)
    ejecutar(at)
    assert at.session_state["ultima_ejecucion"]["inferencia"].hechos["heuristica_disponible"] is False


@pytest.mark.parametrize(
    "archivo, inicio, objetivo, hay_casilla",
    [
        ("grafo_extendido.json", "A", "H", True),
        ("grafo_extendido.json", "A", "G", True),  # la h declarada es hacia H, pero hay h(n)
        ("grafo_lista.json", "A", "H", False),
        ("grafo_costos.json", "A", "H", False),
        ("arbol_dirigido.json", "x0", "x3", False),
        ("laberinto_clase.json", None, None, False),  # Manhattan se deriva: no hay nada que desmarcar
        ("laberinto_notas.json", None, None, False),
    ],
)
def test_la_casilla_de_heuristica_solo_existe_con_h_declarada(archivo, inicio, objetivo, hay_casilla):
    at = abrir(archivo, inicio, objetivo)
    assert not at.exception
    claves = {casilla.key for casilla in at.checkbox}
    assert (f"usar_heuristica::{archivo}" in claves) == hay_casilla
    assert len(claves) == (1 if hay_casilla else 0)


# --- recomendación ---

# (archivo, inicio, objetivo, meta, prioridad, recomendados que van marcados por defecto)
DEFECTOS = [
    ("laberinto_clase.json", None, None, "menor_costo", "garantia", ["BFS"]),
    ("laberinto_clase.json", None, None, "menos_pasos", "garantia", ["BFS"]),
    ("laberinto_clase.json", None, None, "ruta_cualquiera", "velocidad", ["DFS", "Greedy"]),
    ("laberinto_notas.json", None, None, "menor_costo", "velocidad", ["BFS"]),
    ("grafo_extendido.json", "A", "H", "menor_costo", "garantia", ["UCS", "A*"]),
    ("grafo_extendido.json", "A", "H", "menor_costo", "velocidad", ["UCS", "A*"]),
    ("grafo_extendido.json", "A", "H", "menos_pasos", "garantia", ["BFS"]),
    ("grafo_extendido.json", "A", "H", "ruta_cualquiera", "velocidad", ["DFS", "Greedy"]),
    ("grafo_extendido.json", "A", "G", "menor_costo", "garantia", ["UCS"]),  # h es hacia H
    ("grafo_extendido.json", "A", "G", "ruta_cualquiera", "velocidad", ["DFS"]),
    ("grafo_costos.json", "A", "H", "menor_costo", "garantia", ["UCS"]),
    ("grafo_costos.json", "A", "H", "menos_pasos", "garantia", ["BFS"]),
    ("grafo_costos.json", "A", "H", "ruta_cualquiera", "velocidad", ["DFS"]),
    ("grafo_lista.json", "A", "H", "menor_costo", "garantia", ["BFS"]),
    ("grafo_lista.json", "A", "H", "ruta_cualquiera", "velocidad", ["DFS"]),
    ("arbol_dirigido.json", "x0", "x3", "menos_pasos", "garantia", ["BFS"]),
]


@pytest.mark.parametrize("archivo, inicio, objetivo, meta, prioridad, recomendados", DEFECTOS)
def test_el_multiselect_arranca_con_los_recomendados(
    archivo, inicio, objetivo, meta, prioridad, recomendados
):
    at = abrir(archivo, inicio, objetivo)
    responder(at, archivo, meta=meta, prioridad=prioridad)
    assert not at.exception
    assert algoritmos_marcados(at, archivo) == recomendados
    assert nombres_del_grupo(at, "Recomendados") == recomendados
    # Los compatibles que no se recomiendan se ofrecen, pero no van marcados.
    opciones = at.multiselect(key=f"algoritmos::{archivo}").options
    assert set(recomendados) <= set(opciones)
    assert nombres_del_grupo(at, "Compatibles") == [a for a in opciones if a not in recomendados]
    # Con recomendados no sale ninguno de los avisos de "sin recomendación".
    assert not any(
        AVISO_SIN_RECOMENDACION in aviso or AVISO_COSTOS_NEGATIVOS in aviso for aviso in avisos(at)
    )



def test_cambiar_las_respuestas_recalcula_la_recomendacion():
    archivo = "grafo_extendido.json"
    at = abrir(archivo, "A", "H")
    assert algoritmos_marcados(at, archivo) == ["UCS", "A*"]

    # Las opciones no cambian, solo lo recomendado: Streamlit no reinicia la lista por sí
    # solo (ver ``elegir_algoritmos``), y lo que el usuario había marcado a mano se descarta.
    elegir_solo(at, archivo, ["DFS"])
    responder(at, archivo, meta="menos_pasos")
    assert at.multiselect(key=f"algoritmos::{archivo}").options == list(ALGORITMOS)
    assert algoritmos_marcados(at, archivo) == ["BFS"]
    assert nombres_del_grupo(at, "Recomendados") == ["BFS"]

    responder(at, archivo, meta="ruta_cualquiera", prioridad="velocidad")
    assert algoritmos_marcados(at, archivo) == ["DFS", "Greedy"]
    assert nombres_del_grupo(at, "Recomendados") == ["DFS", "Greedy"]

    responder(at, archivo, meta="menor_costo")
    assert algoritmos_marcados(at, archivo) == ["UCS", "A*"]
    assert not at.exception


def test_cambiar_el_objetivo_reinicia_el_multiselect_a_la_nueva_recomendacion():
    archivo = "grafo_extendido.json"
    at = abrir(archivo, "A", "H")
    elegir_solo(at, archivo, ["BFS"])  # el usuario cambió la selección a mano
    assert algoritmos_marcados(at, archivo) == ["BFS"]

    at.selectbox(key=f"objetivo::{archivo}").select("G").run()  # cambian las opciones
    assert at.multiselect(key=f"algoritmos::{archivo}").options == ["BFS", "DFS", "UCS"]
    assert algoritmos_marcados(at, archivo) == ["UCS"]  # de nuevo, lo recomendado

    at.selectbox(key=f"objetivo::{archivo}").select("H").run()
    assert algoritmos_marcados(at, archivo) == ["UCS", "A*"]


def test_si_la_recomendacion_no_cambia_la_seleccion_del_usuario_se_conserva():
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    elegir_solo(at, archivo, ["BFS", "UCS"])
    at.selectbox(key=f"objetivo::{archivo}").select("G").run()  # sin h: mismas opciones
    assert algoritmos_marcados(at, archivo) == ["BFS", "UCS"]


def test_las_advertencias_van_con_cada_algoritmo():
    archivo = "grafo_costos.json"
    at = abrir(archivo, "A", "H")  # menor costo: R15 avisa de BFS y DFS
    recomendados, compatibles = texto_del_grupo(at, "Recomendados"), texto_del_grupo(at, "Compatibles")
    assert nombres_del_grupo(at, "Recomendados") == ["UCS"]
    assert "Aviso" not in recomendados
    assert nombres_del_grupo(at, "Compatibles") == ["BFS", "DFS"]
    assert compatibles.count("BFS y DFS no garantizan el menor costo") == 2  # uno por algoritmo

    responder(at, archivo, meta="menos_pasos")  # R12: BFS se recomienda, pero ignora costos
    assert nombres_del_grupo(at, "Recomendados") == ["BFS"]
    assert "ignora costos" in texto_del_grupo(at, "Recomendados")


def test_los_excluidos_no_llevan_advertencias_y_se_escapan():
    at = abrir("grafo_costos.json", "A", "H")
    texto = texto_del_grupo(at, "Excluidos")
    assert "- Greedy: " in texto and "- A\\*: " in texto  # el nombre con su asterisco escapado
    assert "Aviso" not in texto
    assert excluidos_mostrados(at).keys() == {"Greedy", "A*"}



# --- sin recomendación ---


def test_ruta_cualquiera_con_garantia_no_recomienda_nada_y_lo_dice():
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    responder(at, archivo, meta="ruta_cualquiera", prioridad="garantia")
    assert not at.exception
    assert algoritmos_marcados(at, archivo) == []
    assert nombres_del_grupo(at, "Recomendados") == []
    textos = avisos(at)
    assert any(AVISO_SIN_RECOMENDACION in aviso and "cambia la prioridad a rapidez" in aviso
               for aviso in textos)
    assert not any(AVISO_COSTOS_NEGATIVOS in aviso for aviso in textos)
    assert any(AL_MENOS_UNO in aviso for aviso in textos)  # la advertencia de siempre se conserva
    (boton,) = botones_ejecutar(at)
    assert boton.disabled

    responder(at, archivo, prioridad="velocidad")  # con prisa sí hay recomendación (DFS)
    assert not any(AVISO_SIN_RECOMENDACION in aviso for aviso in avisos(at))
    assert algoritmos_marcados(at, archivo) == ["DFS"]


def test_con_costos_negativos_ningun_algoritmo_garantiza_el_menor_costo():
    archivo = "negativo.json"
    at = abrir(archivo, "A", "C", archivos={archivo: cargar_texto(GRAFO_CON_NEGATIVO)})
    assert not at.exception
    assert algoritmos_marcados(at, archivo) == []
    textos = avisos(at)
    assert any(AVISO_COSTOS_NEGATIVOS in aviso and "elige uno de los compatibles" in aviso
               for aviso in textos)
    assert not any(AVISO_SIN_RECOMENDACION in aviso for aviso in textos)
    assert any(AL_MENOS_UNO in aviso for aviso in textos)

    excluidos = excluidos_mostrados(at)
    assert set(excluidos) == {"UCS", "Greedy", "A*"}
    razon_r06 = next(regla.razon for regla in REGLAS if regla.id == "R06")
    assert all(razon_r06 in razon for razon in excluidos.values())
    assert nombres_del_grupo(at, "Compatibles") == ["BFS", "DFS"]
    assert texto_del_grupo(at, "Compatibles").count("no garantizan el menor costo") == 2

    # BFS y DFS se pueden elegir a mano y se comparan.
    elegir_solo(at, archivo, ["BFS", "DFS"])
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert etiquetas_de_pestanas(at) == ["BFS", "DFS", PESTANA_COMPARATIVA]



# --- reglas activadas ---


def test_las_reglas_activadas_muestran_id_condicion_conclusion_y_razon():
    at = abrir("grafo_lista.json", "A", "H")
    mostradas = reglas_mostradas(at)
    reglas = {regla.id: regla for regla in REGLAS}
    # Primero se derivan hechos (R04) y luego se concluye, en el orden de la base de reglas.
    assert [re.match(r"\*\*(\w+)\*\*", texto).group(1) for texto in mostradas] == [
        "R04", "R02", "R05", "R09", "R10",
    ]
    for texto in mostradas:
        regla = reglas[re.match(r"\*\*(\w+)\*\*", texto).group(1)]
        assert regla.descripcion in texto
        assert describir_efecto(regla.efecto) in texto
        assert regla.razon in texto
    assert not any(SIN_EFECTO in texto for texto in mostradas)
    assert [expansor.label for expansor in at.expander] == ["Reglas activadas"]
    assert not at.expander[0].proto.expanded  # cerrado: es para quien quiera ver el detalle


def test_una_regla_cuyo_recomendado_quedo_excluido_se_marca_sin_efecto():
    archivo = "negativo.json"
    at = abrir(archivo, "A", "C", archivos={archivo: cargar_texto(GRAFO_CON_NEGATIVO)})
    mostradas = reglas_mostradas(at)
    marcadas = [texto for texto in mostradas if SIN_EFECTO in texto]
    assert len(marcadas) == 1
    assert marcadas[0].startswith("**R11**")  # R11 recomienda UCS, y R06 lo excluyó
    assert "R06" in "".join(mostradas)  # la que lo excluyó sí está, sin marca


def test_la_traza_de_un_laberinto_no_habla_de_aristas():
    at = abrir("laberinto_clase.json")
    mostradas = reglas_mostradas(at)
    (r04,) = [texto for texto in mostradas if texto.startswith("**R04**")]
    assert "aristas" not in r04
    (r07,) = [texto for texto in mostradas if texto.startswith("**R07**")]
    assert "del archivo" not in r07  # en un laberinto la h no viene en el JSON: la deriva R03


# --- ejecución y comparativa ---


def test_un_solo_algoritmo_mide_su_tiempo_pero_no_muestra_comparativa():
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")  # el recomendado es BFS
    ejecutar(at)
    assert not at.exception
    assert etiquetas_de_pestanas(at) == ["BFS"]
    assert len(at.dataframe) == 1
    # El resumen de ejecución lleva el tiempo aunque no haya con qué comparar.
    assert at.session_state["ultima_ejecucion"]["resultados"]["BFS"].tiempo_s > 0


def test_con_dos_o_mas_algoritmos_se_mide_el_tiempo_y_sale_la_comparativa():
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    elegir_todos(at, archivo)
    ejecutar(at)
    assert etiquetas_de_pestanas(at) == ["BFS", "DFS", "UCS", PESTANA_COMPARATIVA]
    resultados = at.session_state["ultima_ejecucion"]["resultados"]
    assert all(res.tiempo_s > 0 for res in resultados.values())
    # Son los mismos resultados que muestran las pestañas de cada algoritmo.
    assert RUTA_A_H in valores(pestana(at, "BFS").success)
    assert len(tablas_de_pasos(at)) == 3
    assert pestana(at, "BFS").dataframe[0].value.shape[0] == len(resultados["BFS"].pasos)


def test_la_comparativa_explica_en_parrafos_separados():
    archivo = "grafo_extendido.json"
    at = abrir(archivo, "A", "H")
    elegir_todos(at, archivo)
    ejecutar(at)
    ultima = at.session_state["ultima_ejecucion"]
    texto = explicar(list(ultima["resultados"].values()), ultima["inferencia"])
    parrafos = texto.split("\n\n")
    assert len(parrafos) >= 3  # UCS y A*, los demás y las reglas

    mostrados = explicacion_mostrada(at)
    assert [desescapar(mostrado) for mostrado in mostrados] == parrafos
    assert any("A\\*" in mostrado for mostrado in mostrados)  # el asterisco va escapado
    assert any("El sistema experto recomendó UCS y A" in desescapar(p) for p in mostrados)


def test_la_explicacion_pasa_por_markdown_seguro_parrafo_a_parrafo(monkeypatch):
    texto = "Primero **negrita** y $\\x$.\n\nSegundo _x_ [a](http://b).\n\n- tercero"
    monkeypatch.setattr(
        "integradora.comparativa.explicacion.explicar", lambda resultados, inferencia=None: texto
    )
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    elegir_todos(at, archivo)
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert explicacion_mostrada(at) == [
        "Primero \\*\\*negrita\\*\\* y \\$\\\\x\\$.",
        "Segundo \\_x\\_ \\[a\\](http\\://b).",
        "\\- tercero",
    ]


def test_si_la_explicacion_falla_la_tabla_se_muestra_igual(monkeypatch):
    def falla(resultados, inferencia=None):
        raise ValueError("falla de prueba")

    monkeypatch.setattr("integradora.comparativa.explicacion.explicar", falla)
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    elegir_todos(at, archivo)
    ejecutar(at)
    assert not at.exception
    assert len(pestana(at, PESTANA_COMPARATIVA).dataframe[0].value) == 3
    (error,) = at.error
    assert "explicar" in error.value and "falla de prueba" not in error.value


def test_si_la_tabla_comparativa_falla_la_explicacion_se_muestra_igual(monkeypatch):
    def falla(resultados):
        raise ValueError("falla de prueba")

    monkeypatch.setattr("integradora.comparativa.tabla.tabla_comparativa", falla)
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    elegir_todos(at, archivo)
    ejecutar(at)
    assert not at.exception
    assert len(pestana(at, PESTANA_COMPARATIVA).markdown) >= 1
    (error,) = at.error
    assert "tabla" in error.value and "falla de prueba" not in error.value


def test_con_un_solo_resultado_valido_no_hay_comparativa(monkeypatch):
    monkeypatch.setitem(ALGORITMOS, "DFS", Algoritmo("DFS", roto, False))
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    elegir_solo(at, archivo, ["BFS", "DFS"])
    ejecutar(at)
    assert not at.exception
    assert etiquetas_de_pestanas(at) == ["BFS", "DFS"]
    assert len(at.error) == 1
    assert len(at.dataframe) == 1


# --- persistencia: firma e inferencia ---



def test_cambiar_una_respuesta_oculta_los_resultados_aunque_la_seleccion_no_cambie():
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    ejecutar(at)
    assert len(tablas_de_pasos(at)) == 1

    responder(at, archivo, prioridad="velocidad")  # el recomendado sigue siendo BFS
    assert algoritmos_marcados(at, archivo) == ["BFS"]
    assert tablas_de_pasos(at) == [] and len(at.success) == 0

    responder(at, archivo, prioridad="garantia")  # vuelve a coincidir con la ejecución
    assert len(tablas_de_pasos(at)) == 1


def test_cambiar_la_casilla_de_heuristica_oculta_los_resultados():
    archivo = "grafo_extendido.json"
    at = abrir(archivo, "A", "H")
    ejecutar(at)
    assert len(tablas_de_pasos(at)) == 2  # UCS y A*
    responder(at, archivo, usar_heuristica=False)
    assert tablas_de_pasos(at) == []
    responder(at, archivo, usar_heuristica=True)
    assert len(tablas_de_pasos(at)) == 2


# --- si el motor falla ---


def test_si_el_motor_falla_se_ofrece_todo_con_un_error_y_sin_excepcion(monkeypatch):
    def falla(hechos, meta, prioridad):
        raise ValueError("falla de prueba")

    monkeypatch.setattr("integradora.experto.motor.inferir", falla)
    archivo = "grafo_extendido.json"
    at = abrir(archivo)
    assert not at.exception
    (error,) = at.error
    assert "sistema experto" in error.value and "falla de prueba" not in error.value
    # Como antes del sistema experto: todo lo que se puede ejecutar, y todo marcado.
    opciones = ["BFS", "DFS", "UCS", "Greedy", "A*"]
    assert at.multiselect(key=f"algoritmos::{archivo}").options == opciones
    assert algoritmos_marcados(at, archivo) == opciones
    assert texto_del_grupo(at, "Recomendados") is None

    ejecutar(at)
    assert not at.exception
    assert etiquetas_de_pestanas(at) == [*opciones, PESTANA_COMPARATIVA]
    assert at.session_state["ultima_ejecucion"]["inferencia"] is None
    assert len(at.error) == 1  # el del motor; la comparativa se explica sin inferencia
    assert len(pestana(at, PESTANA_COMPARATIVA).markdown) >= 1


def test_si_el_analisis_falla_se_ofrece_todo_con_un_error_y_sin_excepcion(monkeypatch):
    def falla(problema, objetivo=None):
        raise ValueError("falla de prueba")

    monkeypatch.setattr("integradora.experto.hechos.analizar", falla)
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")
    assert not at.exception
    (error,) = at.error
    assert "sistema experto" in error.value and "falla de prueba" not in error.value
    assert algoritmos_marcados(at, archivo) == ["BFS", "DFS", "UCS"]
    # No hay preguntas del experto; solo queda la dirección, que no depende de él.
    assert {radio.key for radio in at.radio} == {f"direccion::{archivo}"}
    ejecutar(at)
    assert not at.exception
    assert etiquetas_de_pestanas(at) == ["BFS", "DFS", "UCS", PESTANA_COMPARATIVA]


# --- todas las combinaciones de los ejemplos ---


@pytest.mark.parametrize("ejemplo", EJEMPLOS_DE_BUSQUEDA)
def test_cada_ejemplo_con_cada_meta_y_prioridad_se_recomienda_y_se_ejecuta_sin_fallos(ejemplo):
    problema = cargar_ejemplo(ejemplo).problema
    at = abrir(ejemplo)
    if isinstance(problema, ProblemaGrafo):
        elegir_nodos(at, ejemplo, *extremos_validos(problema))
    for meta in OPCIONES_META[analizar(problema)["tipo"]]:
        for prioridad in PRIORIDADES:
            donde = (ejemplo, meta, prioridad)
            responder(at, ejemplo, meta=meta, prioridad=prioridad)
            assert not at.exception, donde
            assert len(at.error) == 0, donde
            marcados = algoritmos_marcados(at, ejemplo)
            assert set(marcados) <= set(at.multiselect(key=f"algoritmos::{ejemplo}").options), donde
            if not marcados:
                continue
            ejecutar(at)
            assert not at.exception, donde
            assert len(at.error) == 0, donde
            hay_comparativa = PESTANA_COMPARATIVA in etiquetas_de_pestanas(at)
            assert hay_comparativa == (len(marcados) >= 2), donde


def test_el_laberinto_de_8_movimientos_corre_con_todos_los_algoritmos_y_a_estrella_iguala_a_ucs():
    at = nueva_app()
    elegir_archivo(at, "laberinto_8_movimientos.json")
    clave = "algoritmos::laberinto_8_movimientos.json"
    assert at.multiselect(key=clave).options == ["BFS", "DFS", "UCS", "Greedy", "A*"]
    elegir_todos(at, "laberinto_8_movimientos.json")
    ejecutar(at)
    assert not at.exception
    assert len(at.error) == 0
    costos = {}
    for nombre, pestana in zip(("UCS", "A*"), (at.tabs[2], at.tabs[4])):
        (ruta,) = [exito.value for exito in pestana.success]
        assert ruta.startswith("Ruta: (0, 0) → ") and ruta.endswith(" → (4, 4)")
        (costo,) = [t for t in valores(pestana.markdown) if t.startswith("**Costo:**")]
        costos[nombre] = costo.split(" · ")[0]
    assert costos["UCS"] == costos["A*"]  # la h del laberinto de 8 movimientos es admisible


# ---------------------------------------------------------------------------
# Tarea 28: dirección, laberinto, experimento, seis evidencias, comparación y reinicio
# ---------------------------------------------------------------------------

# Solo aristas de ida: el archivo no declara ``dirigido`` y por sus aristas se detecta dirigido.
SOLO_IDA = '{"A": ["B"], "B": ["C"], "C": []}'
# Un grafo en el que Z no se alcanza desde A, con la dirección declarada.
INALCANZABLE = '{"dirigido": true, "grafo": {"A": ["B"], "B": [], "Z": []}}'
SEIS_EVIDENCIAS = [
    "1. Representación gráfica",
    "2. Tabla de iteraciones",
    "3. Orden de búsqueda",
    "4. Ruta objetivo",
    "5. Resumen de ejecución",
    "6. Condición de terminación",
]


def texto_de(pestana_) -> list[str]:
    """Todo el markdown de una pestaña, sin los escapes."""
    return [desescapar(valor) for valor in valores(pestana_.markdown)]


def subida(nombre: str, texto: str) -> dict[str, ResultadoCarga]:
    return {nombre: cargar_texto(texto)}


def encabezados_de(textos: list[str]) -> list[str]:
    """Los encabezados de markdown (``##### 1. Algo``) de ``textos``, sin las almohadillas."""
    return [re.sub(r"^#+ ", "", t) for t in textos if re.match(r"^#+ ", t)]


def test_pregunta_de_direccion_solo_si_no_se_declara():
    declarado = abrir("grafo_extendido.json")  # declara "dirigido": false
    assert "direccion::grafo_extendido.json" not in {r.key for r in declarado.radio}

    at = abrir("grafo_lista.json")  # no lo declara; sus aristas son recíprocas
    radio = at.radio(key="direccion::grafo_lista.json")
    assert radio.options == ["No dirigido", "Dirigido"]
    assert radio.value == "No dirigido"
    assert any("no declara" in texto and "No dirigido" in texto for texto in textos_markdown(at))

    solo_ida = abrir("flechas.json", archivos=subida("flechas.json", SOLO_IDA))
    assert solo_ida.radio(key="direccion::flechas.json").value == "Dirigido"
    assert any("sin su inversa" in texto for texto in textos_markdown(solo_ida))


def test_direccion_no_dirigido_agrega_inversas():
    at = abrir("flechas.json", "C", "A", archivos=subida("flechas.json", SOLO_IDA))
    ejecutar(at)
    assert [exito.value for exito in at.success] == []  # dirigido: de C no se llega a A
    assert any("Sin camino" in texto for texto in texto_de(pestana(at, "BFS")))

    at.radio(key="direccion::flechas.json").set_value("No dirigido").run()
    assert not at.exception
    assert len(at.tabs) == 0  # cambiar la dirección deja obsoletos los resultados
    ejecutar(at)
    assert "Ruta: C → B → A" in [exito.value for exito in at.success]


def test_aviso_costo_unitario():
    at = abrir("grafo_lista.json", "A", "H")
    elegir_solo(at, "grafo_lista.json", ["BFS"])
    assert not any("costo unitario" in aviso.value for aviso in at.info)

    elegir_solo(at, "grafo_lista.json", ["BFS", "UCS"])
    (aviso,) = [aviso for aviso in at.info if "costo unitario" in aviso.value]
    assert "UCS" in aviso.value and "cada arista cuesta 1" in aviso.value

    con_costos = abrir("grafo_costos.json")
    elegir_solo(con_costos, "grafo_costos.json", ["UCS"])
    assert not any("costo unitario" in aviso.value for aviso in con_costos.info)


def test_laberinto_ocho_movimientos():
    abierto = "abierto.json"
    texto = '{"laberinto": [[0, 0], [0, 0]], "inicio": [0, 0], "objetivo": [1, 1]}'
    at = abrir(abierto, archivos=subida(abierto, texto))
    movimientos = at.radio(key=f"movimientos::{abierto}")
    assert movimientos.options == ["4", "8"] and movimientos.value == "4"
    assert at.number_input(key=f"costo_movimiento::{abierto}").value == 1.0
    ejecutar(at)
    assert "Ruta: (0, 0) → (1, 0) → (1, 1)" in [exito.value for exito in at.success]

    at.radio(key=f"movimientos::{abierto}").set_value("8").run()
    assert len(at.tabs) == 0  # otra regla de movimiento: los resultados anteriores ya no valen
    at.number_input(key=f"costo_movimiento::{abierto}").set_value(2.0).run()
    ejecutar(at)
    assert "Ruta: (0, 0) → (1, 1)" in [exito.value for exito in at.success]
    assert any(texto.startswith("**Costo:** 2 ") for texto in valores(pestana(at, "BFS").markdown))


def test_laberinto_ya_declarado_conserva_sus_movimientos():
    at = abrir("laberinto_8_movimientos.json")
    assert at.radio(key="movimientos::laberinto_8_movimientos.json").value == "8"
    assert at.number_input(key="costo_movimiento::laberinto_8_movimientos.json").value == 1.0


def test_hipotesis_visible_antes_de_ejecutar():
    at = abrir("grafo_costos.json")
    assert any(s.value == "Experimento propuesto" for s in at.subheader)
    hipotesis = [t for t in textos_markdown(at) if t.startswith("**Hipótesis:**")]
    assert len(hipotesis) == 1 and len(hipotesis[0]) > 40
    for etiqueta in ("**Pregunta:**", "**Algoritmo principal:**", "**Se contrasta con:**", "**Métricas:**"):
        assert any(t.startswith(etiqueta) for t in textos_markdown(at)), etiqueta
    orden = orden_de_la_pantalla(at)
    assert orden.index("subheader:Experimento propuesto") < orden.index("button:Ejecutar")
    assert len(at.tabs) == 0  # nada se ejecutó todavía


def test_el_experimento_dice_que_descarta_y_que_falta():
    at = abrir("grafo_lista.json")  # sin h(n): Greedy y A* no entran
    elegir_solo(at, "grafo_lista.json", ["BFS"])
    texto = "\n".join(textos_markdown(at))
    assert "**Descartados:**" in texto
    assert "falta h(n)" in texto
    assert "h(n) para el objetivo" in texto  # el dato que habría que añadir al archivo
    assert any("Reglas" in expansor.label for expansor in at.expander)


def test_boton_marca_los_algoritmos_del_experimento():
    archivo = "grafo_lista.json"
    at = abrir(archivo, "A", "H")  # el experimento es BFS contra DFS
    elegir_solo(at, archivo, ["UCS"])
    assert algoritmos_marcados(at, archivo) == ["UCS"]
    (boton,) = [b for b in at.button if b.label == "Marcar los algoritmos del experimento"]
    boton.click()
    at.run()
    assert not at.exception
    assert algoritmos_marcados(at, archivo) == ["BFS", "DFS"]  # solo el principal y su contraste


def test_seis_evidencias_por_algoritmo():
    at = abrir("grafo_costos.json", "A", "H")
    elegir_solo(at, "grafo_costos.json", ["BFS", "UCS"])
    ejecutar(at)
    for nombre in ("BFS", "UCS"):
        textos = texto_de(pestana(at, nombre))
        assert encabezados_de(textos) == SEIS_EVIDENCIAS, nombre  # las seis, en el orden del manual
        assert any(t.startswith("**Costo:**") for t in textos)
        assert any(t.startswith("**Orden de expansión:**") for t in textos)
        (resumen,) = [t for t in textos if t.startswith("**Longitud del camino:**")]
        assert "**Iteraciones:**" in resumen and "**Tiempo:**" in resumen and " ms" in resumen
        assert "Objetivo alcanzado" in textos
        assert len(pestana(at, nombre).dataframe) == 1  # su propia tabla de iteraciones
    # las evidencias no se mezclan: cada algoritmo trae su propia tabla de iteraciones
    columnas = [list(t.value.columns) for t in tablas_de_pasos(at)]
    assert columnas[0] != columnas[1]


def test_el_orden_de_busqueda_dice_que_son_expandidos():
    at = abrir("grafo_lista.json", "A", "H")
    ejecutar(at)
    leyendas = [c.value for c in pestana(at, "BFS").caption]
    assert any("expandidos" in leyenda and "extraídos de la frontera" in leyenda for leyenda in leyendas)


def test_el_resumen_trae_tiempo_aunque_sea_un_solo_algoritmo():
    at = abrir("grafo_lista.json", "A", "H")
    ejecutar(at)
    assert [p.label for p in at.tabs] == ["BFS"]
    resumen = [t for t in texto_de(pestana(at, "BFS")) if t.startswith("**Longitud del camino:**")]
    assert resumen and "**Tiempo:** no medido" not in resumen[0]


def test_sin_camino_se_dice_expresamente():
    at = abrir("inalcanzable.json", "A", "Z", archivos=subida("inalcanzable.json", INALCANZABLE))
    elegir_solo(at, "inalcanzable.json", ["BFS", "DFS"])
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    for nombre in ("BFS", "DFS"):
        textos = texto_de(pestana(at, nombre))
        assert any(t.startswith("**Sin camino**") for t in textos), nombre
        assert "No existe ruta (frontera vacía)" in textos
        assert encabezados_de(textos) == SEIS_EVIDENCIAS


def test_conclusion_de_cinco_partes():
    at = abrir("grafo_costos.json", "A", "H")
    elegir_solo(at, "grafo_costos.json", ["BFS", "UCS"])
    ejecutar(at)
    comparacion = pestana(at, PESTANA_COMPARATIVA)
    textos = texto_de(comparacion)
    partes = ["Criterio", "Resultados", "Favorecido", "Justificación", "Limitaciones"]
    encontradas = [
        parte for parte in partes if any(t.startswith(f"**{parte}:**") for t in textos)
    ]
    assert encontradas == partes
    posiciones = [next(i for i, t in enumerate(textos) if t.startswith(f"**{p}:**")) for p in partes]
    assert posiciones == sorted(posiciones)
    assert any("UCS" in t for t in textos if t.startswith("**Favorecido:**"))
    # además: la tabla, las gráficas de desempeño y el registro de condiciones
    assert len(comparacion.dataframe) == 1
    assert any("Condiciones de la comparación" in t for t in textos)
    assert any("- **Costos:**" in t for t in textos)


def test_cambiar_el_criterio_cambia_la_conclusion():
    at = abrir("grafo_costos.json", "A", "H")
    elegir_solo(at, "grafo_costos.json", ["BFS", "UCS"])
    ejecutar(at)
    criterio = at.selectbox(key="criterio::grafo_costos.json")
    assert criterio.value == "costo"  # la meta por defecto es el menor costo
    antes = [t for t in texto_de(pestana(at, PESTANA_COMPARATIVA)) if t.startswith("**Criterio:**")]
    criterio.select("pasos").run()
    assert not at.exception
    despues = [t for t in texto_de(pestana(at, PESTANA_COMPARATIVA)) if t.startswith("**Criterio:**")]
    assert antes != despues
    assert len(at.tabs) == 3  # los resultados siguen ahí: el criterio no los invalida


def test_comparacion_rechaza_resultados_de_otra_corrida():
    at = abrir("grafo_costos.json", "A", "H")
    elegir_solo(at, "grafo_costos.json", ["BFS", "UCS"])
    ejecutar(at)
    resultados = at.session_state["ultima_ejecucion"]["resultados"]
    resultados["UCS"] = dataclasses.replace(resultados["UCS"], inicio="B")  # otro inicio
    at.run()
    assert not at.exception
    assert any("no se pueden comparar" in aviso.value.lower() for aviso in at.warning)
    favorecidos = [t for t in texto_de(pestana(at, PESTANA_COMPARATIVA)) if t.startswith("**Favorecido:**")]
    assert favorecidos and all("Ninguno" in t for t in favorecidos)  # no se elige un ganador


def test_reiniciar_limpia_estado():
    at = abrir("grafo_costos.json", "A", "H")
    responder(at, "grafo_costos.json", meta="menos_pasos")
    elegir_solo(at, "grafo_costos.json", ["BFS", "UCS"])
    ejecutar(at)
    assert len(at.tabs) == 3

    (reiniciar,) = [b for b in at.button if b.label == "Reiniciar"]
    reiniciar.click()
    at.run()
    assert not at.exception
    assert len(at.tabs) == 0 and len(at.dataframe) == 0
    assert "ultima_ejecucion" not in at.session_state
    assert at.radio(key="meta::grafo_costos.json").value == "menor_costo"  # la respuesta por defecto
    assert at.selectbox(key="archivo").value == "grafo_costos.json"  # el archivo sigue elegido


def test_reiniciar_conserva_los_archivos_subidos():
    at = abrir("flechas.json", archivos=subida("flechas.json", SOLO_IDA))
    (reiniciar,) = [b for b in at.button if b.label == "Reiniciar"]
    reiniciar.click()
    at.run()
    assert "flechas.json" in at.session_state["archivos"]
    assert not at.exception


def test_errores_no_terminan_la_sesion(monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("falla de prueba")

    for modulo, nombre in (
        ("integradora.comparativa.explicacion", "conclusion_automatica"),
        ("integradora.visual.comparativa", "dibujar_desempeno"),
        ("integradora.comparativa.tabla", "registro_de_condiciones"),
        ("integradora.experto.experimentos", "proponer_experimento"),
    ):
        monkeypatch.setattr(f"{modulo}.{nombre}", falla)
    at = abrir("grafo_costos.json", "A", "H")
    elegir_solo(at, "grafo_costos.json", ["BFS", "UCS"])
    ejecutar(at)
    assert not at.exception  # la sesión sigue viva
    assert any("No se pudo" in error.value for error in at.error)
    assert etiquetas_de_pestanas(at) == ["BFS", "UCS", PESTANA_COMPARATIVA]
    assert len(tablas_de_pasos(at)) == 2  # lo demás se muestra completo
    assert len(at.success) == 2  # la ruta de cada algoritmo se muestra igual


# ---------------------------------------------------------------------------
# Optimización: la pantalla de Hill Climbing y del algoritmo genético
# ---------------------------------------------------------------------------

OPT = "optimizacion_funcion.json"
PAISAJE = "optimizacion_paisaje.json"
PESTANA_HC = "Hill Climbing"
PESTANA_GENETICO = "Genético"
EVIDENCIAS_GENETICO = [
    "1. Representación gráfica",
    "2. Tabla de iteraciones",
    "3. Secuencia de mejores soluciones",
    "4. Mejor solución",
    "5. Resumen de ejecución",
    "6. Condición de terminación",
]
PARAMETROS_BASE = {
    "poblacion": 60, "generaciones": 120, "elitismo": 2,
    "prob_cruce": 0.8, "prob_mutacion": 0.1, "semilla": 42,
}
HC_BASE = {"max_laterales": 5, "reinicios": 5, "max_iteraciones": 1000, "paso_relativo": 0.01}
CLAVES_DE_BUSQUEDA = ("inicio", "objetivo", "algoritmos", "prioridad", "meta", "usar_heuristica")


def funcion_en_json(funcion: str, variables: str = '{"x": [-5, 5]}', extra: str = "") -> str:
    return (
        f'{{"tipo": "optimizacion", "objetivo": "max", "funcion_objetivo": "{funcion}", '
        f'"variables": {variables}{extra}}}'
    )


def ajustar(at: AppTest, archivo: str, **valores) -> AppTest:
    """Escribe valores en los campos ``ga_<nombre>::archivo`` y recarga una sola vez."""
    for nombre, valor in valores.items():
        at.number_input(key=f"ga_{nombre}::{archivo}").set_value(valor)
    return at.run()


def ajustar_hc(at: AppTest, archivo: str, **valores) -> AppTest:
    """Escribe valores en los campos ``hc_<nombre>::archivo`` y recarga una sola vez."""
    for nombre, valor in valores.items():
        at.number_input(key=f"hc_{nombre}::{archivo}").set_value(valor)
    return at.run()


def tabla_con(at: AppTest, columna: str):
    (tabla,) = [t.value for t in at.dataframe if columna in t.value.columns]
    return tabla


def tabla_del_genetico(at: AppTest):
    return tabla_con(at, "Fitness promedio")


def tabla_de_corridas(at: AppTest):
    """Las corridas del genético en la pestaña de la comparativa."""
    return tabla_con(at, "Generaciones a converger")


def tabla_del_hc(at: AppTest):
    return tabla_con(at, "Vecinos evaluados")


def tabla_de_corridas_hc(at: AppTest):
    return tabla_con(at, "Paso en que convergió")


def mejor_solucion(at: AppTest, algoritmo: str = PESTANA_GENETICO) -> str:
    """El «Mejor solución: ...» de la pestaña de ``algoritmo`` (cada uno muestra el suyo)."""
    (texto,) = [
        exito.value for exito in pestana(at, algoritmo).success
        if exito.value.startswith("Mejor solución")
    ]
    return desescapar(texto)


def errores_de(at: AppTest) -> list[str]:
    return [desescapar(error.value) for error in at.error]


def test_optimizacion_funcion_flujo_completo():
    at = abrir(OPT)
    assert not at.exception and len(at.error) == 0
    assert at.radio(key=f"modo::{OPT}").value == "Maximizar"  # el archivo pide max
    assert {n: at.number_input(key=f"ga_{n}::{OPT}").value for n in PARAMETROS_BASE} == PARAMETROS_BASE
    assert {n: at.number_input(key=f"hc_{n}::{OPT}").value for n in HC_BASE} == HC_BASE
    assert at.number_input(key=f"ga_corridas::{OPT}").value == 10
    assert len(at.dataframe) == 0 and len(at.tabs) == 0  # nada antes de ejecutar

    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert etiquetas_de_pestanas(at) == [PESTANA_HC, PESTANA_GENETICO, "Comparativa (10 corridas)"]
    assert len(tabla_del_genetico(at)) == 121  # generación 0 y las 120 siguientes
    assert encabezados_de(texto_de(pestana(at, PESTANA_GENETICO))) == EVIDENCIAS_GENETICO
    assert encabezados_de(texto_de(pestana(at, PESTANA_HC))) == EVIDENCIAS_GENETICO
    assert mejor_solucion(at).startswith("Mejor solución: x = 3, y = -1")
    assert "valor 10" in mejor_solucion(at)
    assert mejor_solucion(at, PESTANA_HC).startswith("Mejor solución: x = 3")  # el paso es 0.01 del rango
    assert len(tabla_del_hc(at)) > 1
    corridas = tabla_de_corridas(at)
    assert list(corridas["Semilla"]) == list(range(42, 52))
    assert list(tabla_de_corridas_hc(at)["Semilla"]) == list(range(42, 52))
    # HC: trayectoria y convergencia; genético: función y convergencia; comparativa: una gráfica.
    assert len(at.get("image")) == 5


def test_optimizacion_paisaje_flujo_completo():
    at = abrir(PAISAJE)
    assert not at.exception and len(at.error) == 0
    assert at.radio(key=f"modo::{PAISAJE}").value == "Maximizar"
    assert at.number_input(key=f"ga_poblacion::{PAISAJE}").value == 20  # base del paisaje
    assert at.number_input(key=f"ga_generaciones::{PAISAJE}").value == 40
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert etiquetas_de_pestanas(at) == [PESTANA_HC, PESTANA_GENETICO, "Comparativa (10 corridas)"]
    assert len(tabla_del_genetico(at)) == 41
    assert mejor_solucion(at).startswith("Mejor solución: x = 8")
    assert "valor 12" in mejor_solucion(at)
    assert mejor_solucion(at, PESTANA_HC).startswith("Mejor solución: x = 8")  # 5 reinicios lo encuentran
    assert "valor 12" in mejor_solucion(at, PESTANA_HC)


def test_la_tabla_de_cada_optimizacion_se_serializa_con_arrow():
    for archivo in (OPT, PAISAJE):
        at = abrir(archivo)
        ejecutar(at)
        for tabla in at.dataframe:
            pa.Table.from_pandas(tabla.value)  # lo que Streamlit hace al dibujarla


def test_minimizar_cambia_el_modo():
    at = abrir(OPT)
    at.radio(key=f"modo::{OPT}").set_value("Minimizar")
    at.run()
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert tabla_del_genetico(at)["Mejor fitness"].iloc[-1] < 0  # el máximo era 10
    assert tabla_del_hc(at)["Mejor valor"].iloc[-1] < 0
    condiciones = [m for m in texto_de(pestana(at, "Comparativa (10 corridas)")) if "Se busca" in m]
    assert any("minimizar" in texto for texto in condiciones)

    at.radio(key=f"modo::{OPT}").set_value("Maximizar")
    at.run()
    assert len(at.dataframe) == 0  # el resultado viejo no se muestra con otra respuesta


def test_el_modo_por_defecto_sigue_al_archivo():
    parabola = funcion_en_json("x**2 + 10").replace('"max"', '"min"')
    minimo = abrir("minimo.json", archivos=subida("minimo.json", parabola))
    assert minimo.radio(key="modo::minimo.json").value == "Minimizar"
    ejecutar(minimo)
    assert "(valor 10)" in mejor_solucion(minimo)  # el mínimo; el máximo en [-5, 5] sería 35
    assert mejor_solucion(minimo, PESTANA_HC).startswith("Mejor solución: x = ")
    assert float(mejor_solucion(minimo, PESTANA_HC).rsplit("valor ", 1)[1].rstrip(")")) < 10.01

    paisaje = (
        '{"tipo": "optimizacion", "problema": "paisaje_discreto", "objetivo": "min", '
        '"dominio": {"min": 0, "max": 4, "paso": 1}, "valores_objetivo": [3, 1, 2, 5, 4]}'
    )
    at = abrir("valle.json", archivos=subida("valle.json", paisaje))
    assert at.radio(key="modo::valle.json").value == "Minimizar"
    ejecutar(at)
    assert mejor_solucion(at).startswith("Mejor solución: x = 1")
    assert mejor_solucion(at, PESTANA_HC) == "Mejor solución: x = 1 (valor 1)"


def test_el_orden_de_la_pantalla_de_optimizacion():
    assert orden_de_la_pantalla(abrir(OPT)) == [
        "subheader:Información detectada",
        "subheader:Preguntas",
        f"radio:modo::{OPT}",
        "subheader:Recomendación",
        "subheader:Experimento propuesto",
        "subheader:Parámetros del Hill Climbing",
        *(f"number_input:hc_{n}::{OPT}" for n in
          ("max_laterales", "reinicios", "max_iteraciones", "paso_relativo")),
        "subheader:Parámetros del algoritmo genético",
        *(f"number_input:ga_{n}::{OPT}" for n in
          ("poblacion", "generaciones", "elitismo", "prob_cruce", "prob_mutacion", "semilla")),
        f"number_input:ga_corridas::{OPT}",
        "button:Ejecutar",
    ]


def test_el_sistema_experto_recomienda_hc_y_el_genetico_y_propone_el_experimento_e5():
    at = abrir(OPT)
    assert nombres_del_grupo(at, "Recomendados") == ["Hill Climbing", "Genético"]
    assert "Información detectada" in [s.value for s in at.subheader]
    assert any("Hill Climbing contra genético en N corridas" in texto for texto in textos_markdown(at))
    assert any("Algoritmo principal:** Hill Climbing" in texto for texto in textos_markdown(at))
    # Las corridas del experimento se eligen abajo: el botón de marcar algoritmos no se ofrece.
    assert "Marcar los algoritmos del experimento" not in [b.label for b in at.button]
    assert [e.label for e in at.expander] == ["Reglas activadas"]


def test_no_pregunta_h_ni_modo_en_busqueda_de_rutas():
    for archivo in ("grafo_costos.json", "laberinto_clase.json"):
        claves = {w.key for tipo in ("radio", "number_input") for w in at_get(abrir(archivo), tipo)}
        assert not any(clave.startswith(("modo::", "ga_", "hc_")) for clave in claves if clave), archivo
    # y el flujo de optimización no hace las preguntas de rutas
    at = abrir(OPT)
    claves = {w.key for tipo in ("radio", "number_input", "selectbox", "multiselect", "checkbox")
              for w in at_get(at, tipo) if w.key}
    assert not any(clave.startswith(tuple(f"{c}::" for c in CLAVES_DE_BUSQUEDA)) for clave in claves)


def at_get(at: AppTest, tipo: str):
    return at.get(tipo)


@pytest.mark.parametrize(
    "campo, valor",
    [
        ("poblacion", 1),
        ("generaciones", 0),
        ("elitismo", 60),
        ("elitismo", -1),
        ("prob_cruce", 1.5),
        ("prob_mutacion", -0.1),
    ],
)
def test_parametros_invalidos_bloquean(campo, valor):
    at = abrir(OPT)
    ajustar(at, OPT, **{campo: valor})
    assert not at.exception
    (error,) = at.error
    assert "evaluaciones" not in error.value  # es la regla de los parámetros, no la del tope
    assert len(error.value) > 20
    assert botones_ejecutar(at)[0].disabled is True
    ajustar(at, OPT, **{campo: PARAMETROS_BASE[campo]})  # al corregirlo se puede ejecutar
    assert len(at.error) == 0
    assert botones_ejecutar(at)[0].disabled is False


def test_el_mensaje_de_parametros_invalidos_es_el_de_la_validacion():
    from integradora.datos.modelos import ParametrosGA
    from integradora.optimizacion.genetico import validar_parametros

    at = abrir(OPT)
    ajustar(at, OPT, poblacion=1)
    esperado = validar_parametros(ParametrosGA(poblacion=1))
    assert errores_de(at) == [esperado]


def test_demasiado_trabajo_bloquea_con_el_tope_de_evaluaciones():
    at = abrir(OPT)
    ajustar(at, OPT, generaciones=10_000)  # 10 000 × 58 + 60 evaluaciones por corrida
    (error,) = errores_de(at)
    assert "evaluaciones" in error and "500,000" in error
    assert botones_ejecutar(at)[0].disabled is True

    ajustar(at, OPT, generaciones=120)
    ajustar(at, OPT, corridas=100)  # 101 corridas de 7 020 evaluaciones
    (error,) = errores_de(at)
    assert "evaluaciones" in error
    assert botones_ejecutar(at)[0].disabled is True

    ajustar(at, OPT, corridas=10)
    assert len(at.error) == 0 and botones_ejecutar(at)[0].disabled is False


def test_la_semilla_reproduce_la_corrida_y_otra_semilla_la_cambia():
    primera = abrir(OPT)
    ejecutar(primera)
    segunda = abrir(OPT)
    ejecutar(segunda)
    assert tabla_del_genetico(primera).equals(tabla_del_genetico(segunda))

    otra = abrir(OPT)
    ajustar(otra, OPT, semilla=7)
    ejecutar(otra)
    assert not tabla_del_genetico(otra).equals(tabla_del_genetico(primera))
    assert list(tabla_de_corridas(otra)["Semilla"]) == list(range(7, 17))


def test_el_numero_de_corridas_define_la_pestana_y_las_filas():
    at = abrir(OPT)
    ajustar(at, OPT, corridas=3)
    ejecutar(at)
    assert etiquetas_de_pestanas(at) == [PESTANA_HC, PESTANA_GENETICO, "Comparativa (3 corridas)"]
    assert len(tabla_de_corridas(at)) == 3 and len(tabla_de_corridas_hc(at)) == 3

    minimo = abrir(OPT)
    assert minimo.number_input(key=f"ga_corridas::{OPT}").min == 2  # con una sola no hay comparación


def test_la_comparativa_de_corridas_muestra_el_resumen_y_las_condiciones():
    at = abrir(OPT)
    ejecutar(at)
    textos = texto_de(pestana(at, "Comparativa (10 corridas)"))
    resumen = tabla_con(at, "Algoritmo")
    assert list(resumen["Algoritmo"]) == ["Hill Climbing", "Genético"]
    for columna in ("Mejor valor", "Peor valor", "Media", "Desviación estándar", "Evaluaciones (media)"):
        assert columna in resumen.columns
    assert any("- **Función objetivo:**" in t for t in textos)
    assert any("- **Semillas:** 42, 43" in t or "- **Semillas:** 42 a 51" in t for t in textos)
    assert any("HC: reinicios:** 5" in t for t in textos)  # las condiciones del Hill Climbing


def test_cambiar_un_parametro_oculta_el_resultado_viejo():
    at = abrir(OPT)
    ejecutar(at)
    assert len(at.tabs) == 3
    ajustar(at, OPT, poblacion=30)
    assert len(at.tabs) == 0 and len(at.dataframe) == 0
    ejecutar(at)
    assert len(tabla_del_genetico(at)) == 121
    assert tabla_del_genetico(at)["Tamaño de población"].iloc[-1] == 30

    ajustar_hc(at, OPT, reinicios=2)  # un parámetro del Hill Climbing también deja obsoleto el resultado
    assert len(at.tabs) == 0 and len(at.dataframe) == 0


def test_reiniciar_deja_la_optimizacion_con_los_valores_base():
    at = abrir(OPT)
    ajustar(at, OPT, poblacion=30, corridas=4)
    at.radio(key=f"modo::{OPT}").set_value("Minimizar")
    at.run()
    ejecutar(at)
    (reiniciar,) = [b for b in at.button if b.label == "Reiniciar"]
    reiniciar.click()
    at.run()
    assert not at.exception
    assert len(at.tabs) == 0 and "ultima_ejecucion" not in at.session_state
    assert at.number_input(key=f"ga_poblacion::{OPT}").value == 60
    assert at.number_input(key=f"ga_corridas::{OPT}").value == 10
    assert at.radio(key=f"modo::{OPT}").value == "Maximizar"
    assert at.selectbox(key="archivo").value == OPT


def test_cambio_entre_archivos_no_arrastra_estado():
    at = abrir(OPT)
    ajustar(at, OPT, poblacion=30)
    at.radio(key=f"modo::{OPT}").set_value("Minimizar")
    at.run()
    ejecutar(at)
    assert len(at.tabs) == 3

    elegir_archivo(at, PAISAJE)
    assert not at.exception and len(at.error) == 0
    assert len(at.tabs) == 0 and len(at.dataframe) == 0
    claves = claves_de_widgets(at) | {r.key for r in at.radio}
    assert f"modo::{OPT}" not in claves and f"modo::{PAISAJE}" in claves
    assert at.number_input(key=f"ga_poblacion::{PAISAJE}").value == 20  # no el 30 del otro archivo
    assert at.radio(key=f"modo::{PAISAJE}").value == "Maximizar"  # no el Minimizar del otro

    elegir_archivo(at, OPT)
    assert not at.exception
    assert at.number_input(key=f"ga_poblacion::{OPT}").value == 60  # el estado no se conserva
    assert at.radio(key=f"modo::{OPT}").value == "Maximizar"
    assert len(at.tabs) == 0  # y el resultado de la otra selección no se muestra


def test_de_busqueda_a_optimizacion_y_de_vuelta():
    at = abrir("grafo_costos.json", "A", "H")
    ejecutar(at)
    assert len(tablas_de_pasos(at)) >= 1
    elegir_archivo(at, OPT)
    assert not at.exception and len(at.error) == 0 and len(at.dataframe) == 0
    ejecutar(at)
    assert etiquetas_de_pestanas(at)[0] == PESTANA_HC
    elegir_archivo(at, "grafo_costos.json")
    assert not at.exception
    # Sin inicio ni objetivo (el estado de los widgets no se conserva): solo los avisos de elegir.
    assert [error.value.count("Falta elegir") for error in at.error] == [1, 1]
    assert len(at.dataframe) == 0 and len(at.tabs) == 0  # ni la tabla ni las pestañas del genético


def test_la_tabla_del_genetico_se_trunca_con_aviso():
    at = abrir(OPT)
    ajustar(at, OPT, generaciones=600, corridas=2)
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert len(tabla_del_genetico(at)) == 500
    assert any("primeras 500 de 601" in info.value for info in at.info)


def test_funcion_con_tres_variables_corre_sin_superficie():
    archivo = "tres.json"
    tres = funcion_en_json("-(x**2 + y**2 + z**2)", '{"x": [-1, 1], "y": [-1, 1], "z": [-1, 1]}')
    at = abrir(archivo, archivos=subida(archivo, tres))
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert len(tabla_del_genetico(at)) == 121
    assert any("una o dos variables" in c.value for c in at.caption)


def test_funcion_que_nunca_se_evalua_no_es_un_error():
    archivo = "imposible.json"
    at = abrir(archivo, archivos=subida(archivo, funcion_en_json("1 / (x - x)")))
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert any("Ningún individuo se pudo evaluar" in w.value for w in at.warning)
    assert any("Ningún estado se pudo evaluar" in w.value for w in at.warning)  # el Hill Climbing
    assert not any(e.value.startswith("Mejor solución") for e in at.success)
    for algoritmo in (PESTANA_GENETICO, PESTANA_HC):
        (resumen,) = [t for t in texto_de(pestana(at, algoritmo)) if t.startswith("**Mejor valor:**")]
        assert "sin valor" in resumen


def test_mejor_solucion_que_no_cumple_las_restricciones_se_avisa():
    archivo = "inviable.json"
    inviable = funcion_en_json("x", '{"x": [0, 1]}', ', "restricciones": ["x >= 5"]')
    at = abrir(archivo, archivos=subida(archivo, inviable))
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert any("no cumple" in w.value and "restricciones" in w.value for w in at.warning)


def test_un_genetico_que_falla_no_tumba_la_pantalla(monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("falla de prueba")

    monkeypatch.setattr("integradora.optimizacion.genetico.ejecutar_genetico", falla)
    at = abrir(OPT)
    ejecutar(at)
    assert not at.exception
    assert any("No se pudo ejecutar el algoritmo genético" in e for e in errores_de(at))
    assert len(tabla_del_hc(at)) > 1  # el Hill Climbing se muestra completo
    # La comparativa también usa el genético (comparar_corridas llama a ejecutar_genetico).
    assert any("No se pudieron comparar" in e for e in errores_de(at))


def test_un_hill_climbing_que_falla_no_tumba_la_pantalla(monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("falla de prueba")

    monkeypatch.setattr("integradora.optimizacion.hill_climbing.ejecutar_hill_climbing", falla)
    at = abrir(OPT)
    ejecutar(at)
    assert not at.exception
    assert any("No se pudo ejecutar el Hill Climbing" in e for e in errores_de(at))
    assert len(tabla_del_genetico(at)) == 121  # el genético se muestra completo


def test_una_comparativa_de_corridas_que_falla_no_oculta_la_corrida(monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("falla de prueba")

    monkeypatch.setattr("integradora.comparativa.optimizacion.comparar_hc_y_genetico", falla)
    at = abrir(OPT)
    ejecutar(at)
    assert not at.exception
    assert len(tabla_del_genetico(at)) == 121  # las corridas individuales se muestran completas
    assert len(tabla_del_hc(at)) > 1
    assert any("No se pudieron comparar" in e for e in errores_de(at))


def test_una_grafica_que_falla_no_tumba_la_pantalla_de_optimizacion(monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("falla de prueba")

    monkeypatch.setattr("integradora.visual.optimizacion.dibujar_convergencia", falla)
    monkeypatch.setattr("integradora.visual.optimizacion.dibujar_convergencia_hc", falla)
    monkeypatch.setattr("integradora.visual.optimizacion.dibujar_comparacion_algoritmos", falla)
    at = abrir(OPT)
    ejecutar(at)
    assert not at.exception
    assert len([e for e in errores_de(at) if "No se pudo dibujar" in e]) == 3
    assert len(tabla_del_genetico(at)) == 121 and len(tabla_del_hc(at)) > 1
    assert encabezados_de(texto_de(pestana(at, PESTANA_GENETICO))) == EVIDENCIAS_GENETICO


def test_el_sistema_experto_que_falla_no_impide_ejecutar_el_genetico(monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("falla de prueba")

    monkeypatch.setattr("integradora.experto.hechos.analizar", falla)
    at = abrir(OPT)
    assert any("No se pudo analizar" in e for e in errores_de(at))
    ejecutar(at)
    assert len(tabla_del_genetico(at)) == 121


def test_nombres_de_variable_hostiles_se_muestran_literales_en_optimizacion():
    archivo = "hostil.json"
    texto = funcion_en_json("-(a1**2)", '{"a1": [-3, 3]}')
    at = abrir(archivo, archivos=subida(archivo, texto))
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert mejor_solucion(at).startswith("Mejor solución: a1 = ")


PARTES_DE_LA_CONCLUSION = ["Criterio", "Resultados", "Favorecido", "Justificación", "Limitaciones"]


def partes_de_la_conclusion(textos: list[str]) -> list[str]:
    """Los encabezados ``**Criterio:**``... de la conclusión, en el orden en que se muestran."""
    encontrados = (re.match(r"^\*\*([^:*]+):\*\*", texto) for texto in textos)
    return [m.group(1) for m in encontrados if m and m.group(1) in PARTES_DE_LA_CONCLUSION]


def test_la_conclusion_reconoce_el_empate_en_el_paisaje():
    at = abrir(PAISAJE)
    ejecutar(at)
    textos = texto_de(pestana(at, "Comparativa (10 corridas)"))
    (favorecido,) = [t for t in textos if t.startswith("**Favorecido:**")]
    assert "Empate en calidad" in favorecido and "Hill Climbing" in favorecido  # menos evaluaciones


def test_la_comparativa_de_corridas_trae_la_conclusion_de_cinco_partes():
    at = abrir(OPT)
    ejecutar(at)
    textos = texto_de(pestana(at, "Comparativa (10 corridas)"))
    assert partes_de_la_conclusion(textos) == PARTES_DE_LA_CONCLUSION
    (favorecido,) = [t for t in textos if t.startswith("**Favorecido:**")]
    assert "Genético" in favorecido  # con esta función gana el genético: el HC no llega al óptimo exacto
    assert any(t.startswith("**Limitaciones:**") and "No se conoce el óptimo exacto" in t for t in textos)


def test_la_conclusion_del_paisaje_dice_su_optimo_exacto():
    at = abrir(PAISAJE)
    ejecutar(at)
    textos = texto_de(pestana(at, "Comparativa (10 corridas)"))
    (justificacion,) = [t for t in textos if t.startswith("**Justificación:**")]
    assert "óptimo exacto del paisaje es 12" in justificacion


def test_una_conclusion_de_corridas_que_falla_no_oculta_lo_demas(monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("falla de prueba")

    monkeypatch.setattr("integradora.comparativa.optimizacion.conclusion_hc_vs_genetico", falla)
    at = abrir(OPT)
    ejecutar(at)
    assert not at.exception
    assert any("No se pudo redactar la conclusión" in e for e in errores_de(at))
    assert len(tabla_de_corridas(at)) == 10
    assert len(tabla_del_genetico(at)) == 121


# ---------------------------------------------------------------------------
# Paso a paso: un reproductor por algoritmo bajo la gráfica
# ---------------------------------------------------------------------------


def registrar_dibujos(monkeypatch, modulo, nombre: str) -> list:
    """Anota el ``paso`` con que la app llama a ``modulo.nombre`` y deja que dibuje de verdad."""
    original = getattr(modulo, nombre)
    llamadas: list = []

    def envoltura(*args, **kwargs):
        llamadas.append(kwargs.get("paso"))
        return original(*args, **kwargs)

    monkeypatch.setattr(modulo, nombre, envoltura)
    return llamadas


def busqueda_ejecutada(archivo: str, inicio=None, objetivo=None, algoritmos=None) -> AppTest:
    at = abrir(archivo, inicio, objetivo)
    if algoritmos is None:
        elegir_todos(at, archivo)
    else:
        elegir_solo(at, archivo, algoritmos)
    return ejecutar(at)


def pasos_pedidos(llamadas: list) -> list:
    return [paso for paso in llamadas if paso is not None]


def test_el_paso_a_paso_arranca_apagado_y_la_gráfica_es_la_completa(monkeypatch):
    from integradora.visual import grafo as modulo_grafo

    llamadas = registrar_dibujos(monkeypatch, modulo_grafo, "dibujar_grafo")
    at = busqueda_ejecutada("grafo_lista.json", "A", "H")
    assert not at.exception
    assert [t.key for t in at.toggle] == [f"ver_paso::grafo_lista.json::{n}" for n in ("BFS", "DFS", "UCS")]
    assert all(t.value is False for t in at.toggle)
    assert len(at.slider) == 0
    assert llamadas and pasos_pedidos(llamadas) == []
    assert len(at.get("image")) == 5  # vista previa, una gráfica por algoritmo y la de la comparación


def test_slider_en_app(monkeypatch):
    from integradora.visual import grafo as modulo_grafo

    llamadas = registrar_dibujos(monkeypatch, modulo_grafo, "dibujar_grafo")
    archivo = "grafo_lista.json"
    at = busqueda_ejecutada(archivo, "A", "H")
    pasos = len(at.session_state["ultima_ejecucion"]["resultados"]["BFS"].pasos)
    assert pasos == 8

    at.toggle(key=f"ver_paso::{archivo}::BFS").set_value(True).run()
    assert not at.exception
    assert [s.key for s in at.slider] == [f"paso::{archivo}::BFS"]  # solo el de BFS
    slider = at.slider(key=f"paso::{archivo}::BFS")
    assert (slider.min, slider.max, slider.value) == (0, pasos - 1, 0)
    assert pasos_pedidos(llamadas)[-1:] == [0]

    llamadas.clear()
    slider.set_value(3).run()
    assert not at.exception
    assert pasos_pedidos(llamadas) == [3]  # solo la gráfica de BFS cambia; las otras siguen completas
    assert len(at.get("image")) == 5

    llamadas.clear()
    at.toggle(key=f"ver_paso::{archivo}::BFS").set_value(False).run()
    assert len(at.slider) == 0 and pasos_pedidos(llamadas) == []


def test_slider_del_laberinto_en_app(monkeypatch):
    from integradora.visual import laberinto as modulo_laberinto

    llamadas = registrar_dibujos(monkeypatch, modulo_laberinto, "dibujar_laberinto")
    archivo = "laberinto_con_salida.json"
    at = busqueda_ejecutada(archivo, algoritmos=["BFS", "DFS"])
    assert not at.exception and pasos_pedidos(llamadas) == []
    pasos = len(at.session_state["ultima_ejecucion"]["resultados"]["DFS"].pasos)

    at.toggle(key=f"ver_paso::{archivo}::DFS").set_value(True).run()
    slider = at.slider(key=f"paso::{archivo}::DFS")
    assert (slider.min, slider.max) == (0, pasos - 1)
    llamadas.clear()
    slider.set_value(pasos - 1).run()
    assert not at.exception and pasos_pedidos(llamadas) == [pasos - 1]


def test_cada_algoritmo_tiene_su_propio_paso(monkeypatch):
    from integradora.visual import grafo as modulo_grafo

    llamadas = registrar_dibujos(monkeypatch, modulo_grafo, "dibujar_grafo")
    archivo = "grafo_lista.json"
    at = busqueda_ejecutada(archivo, "A", "H")
    at.toggle(key=f"ver_paso::{archivo}::BFS").set_value(True)
    at.toggle(key=f"ver_paso::{archivo}::DFS").set_value(True).run()
    at.slider(key=f"paso::{archivo}::BFS").set_value(4)
    at.slider(key=f"paso::{archivo}::DFS").set_value(1)
    llamadas.clear()
    at.run()
    assert sorted(pasos_pedidos(llamadas)) == [1, 4]


def test_una_busqueda_de_una_sola_iteracion_no_ofrece_paso_a_paso():
    at = busqueda_ejecutada("grafo_lista.json", "A", "A")
    assert not at.exception
    resultados = at.session_state["ultima_ejecucion"]["resultados"]
    assert all(len(res.pasos) == 1 for res in resultados.values())
    assert len(at.toggle) == 0 and len(at.slider) == 0


def test_cambiar_de_busqueda_deja_el_paso_a_paso_apagado_y_sin_errores():
    archivo = "grafo_lista.json"
    at = busqueda_ejecutada(archivo, "A", "H", algoritmos=["BFS", "DFS"])
    at.toggle(key=f"ver_paso::{archivo}::BFS").set_value(True).run()
    at.slider(key=f"paso::{archivo}::BFS").set_value(7).run()
    elegir_nodos(at, archivo, "A", "B")  # búsqueda de solo 2 iteraciones
    ejecutar(at)
    assert not at.exception
    assert at.toggle(key=f"ver_paso::{archivo}::BFS").value is False
    assert len(at.slider) == 0


def test_la_optimizacion_no_tiene_paso_a_paso():
    at = abrir(OPT)
    ejecutar(at)
    assert not at.exception and len(at.toggle) == 0 and len(at.slider) == 0


def test_dirigido_false_en_el_archivo_se_busca_como_no_dirigido():
    """Una arista escrita una sola vez en un archivo "no dirigido" se recorre en los dos sentidos."""
    nombre = "una_vez.json"
    texto = (
        '{"tipo": "grafo", "dirigido": false,'
        ' "grafo": {"A": {"B": 2, "C": 4}, "B": {"D": 3}, "C": {"D": 1}, "D": {}},'
        ' "inicio": "D", "objetivo": "A"}'
    )
    at = abrir(nombre, archivos=subida(nombre, texto))
    elegir_solo(at, nombre, ["BFS", "UCS"])
    ejecutar(at)
    assert not at.exception and len(at.error) == 0
    assert not any("No existe ruta" in texto_ for texto_ in textos_markdown(at))
    rutas = [exito.value for exito in at.success]
    assert rutas[0] == "Ruta: D → B → A" and rutas[1] == "Ruta: D → C → A"  # BFS y UCS


def test_resubir_un_archivo_con_otro_contenido_restablece_sus_ajustes():
    """Con el mismo nombre pero otro contenido, los campos vuelven a lo que dice el archivo nuevo."""
    nombre = "g.json"
    viejo = (
        '{"tipo": "grafo", "grafo": {"A": ["B"], "B": ["C"], "C": []},'
        ' "inicio": "A", "objetivo": "C"}'
    )
    nuevo = (
        '{"tipo": "grafo", "grafo": {"A": ["B", "C"], "B": [], "C": []},'
        ' "inicio": "A", "objetivo": "B"}'
    )
    at = nueva_app()
    at.file_uploader[0].set_value([(nombre, viejo.encode(), "application/json")]).run()
    elegir_archivo(at, nombre)
    elegir_nodos(at, nombre, "B", "C")  # el usuario cambia lo que el archivo declaraba

    at.file_uploader[0].set_value([(nombre, nuevo.encode(), "application/json")]).run()
    assert not at.exception and len(at.error) == 0
    assert at.selectbox(key=f"inicio::{nombre}").value == "A"  # lo que declara el archivo nuevo
    assert at.selectbox(key=f"objetivo::{nombre}").value == "B"


def test_resubir_un_archivo_de_optimizacion_restablece_los_parametros_del_genetico():
    nombre = "o.json"
    at = nueva_app()
    at.file_uploader[0].set_value(
        [(nombre, funcion_en_json("-(x - 3)**2").encode(), "application/json")]
    ).run()
    elegir_archivo(at, nombre)
    ajustar(at, nombre, poblacion=30)
    assert at.number_input(key=f"ga_poblacion::{nombre}").value == 30

    otro = funcion_en_json("-(x - 1)**2 + 4")
    at.file_uploader[0].set_value([(nombre, otro.encode(), "application/json")]).run()
    assert not at.exception and len(at.error) == 0
    assert at.number_input(key=f"ga_poblacion::{nombre}").value == PARAMETROS_BASE["poblacion"]


def test_resubir_el_mismo_contenido_no_toca_los_ajustes_de_otros_archivos():
    at = nueva_app()
    at.file_uploader[0].set_value(
        [("o.json", funcion_en_json("-(x - 3)**2").encode(), "application/json")]
    ).run()
    elegir_archivo(at, OPT)
    ajustar(at, OPT, poblacion=30)

    at.file_uploader[0].set_value(
        [("o.json", funcion_en_json("-(x - 1)**2 + 4").encode(), "application/json")]
    ).run()
    elegir_archivo(at, OPT)
    assert at.number_input(key=f"ga_poblacion::{OPT}").value == 30  # el ejemplo no se toca
