"""Aplicación Streamlit: búsqueda en grafos, árboles y laberintos (etapa 1: BFS, DFS y UCS).

Este archivo solo orquesta la pantalla; ningún algoritmo vive aquí. Cada bloque de la
pantalla es una función pequeña, para que las etapas siguientes (más algoritmos, sistema
experto, comparativa, genético) añadan bloques sin reescribir los que ya existen.

Reglas que atraviesan todo el archivo:

* **Texto del usuario** (nombres de nodos, de archivos, mensajes de incidencias, la ruta)
  que pasa por una llamada que interpreta markdown (``st.success``, ``st.markdown``,
  ``st.caption``...) se escapa con ``markdown_seguro``: un nodo llamado ``$\\foo$`` o
  ``**x**`` se ve tal cual y no como matemática o negritas.
* **Nunca un traceback**: cada algoritmo, cada tabla y cada gráfica se aíslan con
  ``try/except Exception`` (jamás ``BaseException``: ``st.stop`` y ``st.rerun`` la usan),
  y todo ``main()`` va envuelto una vez más.
* **Una sola ejecución guardada**: ``st.session_state["ultima_ejecucion"]`` guarda la última
  corrida y solo se muestra mientras coincidan el archivo y la selección actuales, de modo
  que cualquier otro widget ni la borra ni muestra resultados obsoletos.
"""
import logging
import os
import re
from contextlib import contextmanager

import streamlit as st

from integradora.busqueda import ALGORITMOS
from integradora.busqueda.espacio import EspacioBusqueda, crear_espacio
from integradora.busqueda.resultado import (
    NOTA_SIN_RUTA,
    PREFIJO_ENTRADA_IGNORADA,
    ResultadoBusqueda,
    pasos_a_dataframe,
)
from integradora.datos.cargador import (
    EXTENSIONES_ADMITIDAS,
    cargar_archivo,
    cargar_ejemplo,
    listar_ejemplos,
)
from integradora.datos.modelos import (
    Incidencia,
    Problema,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ResultadoCarga,
)
from integradora.datos.validador import validar_seleccion
from integradora.visual.grafo import dibujar_grafo
from integradora.visual.laberinto import dibujar_laberinto

LOG = logging.getLogger("integradora.app")

# Opción de la lista de archivos cuando no hay ninguno elegido.
NINGUNO = "(ninguno)"
# Las tablas de iteraciones muestran como mucho tantas filas (el algoritmo corre completo).
MAX_FILAS_TABLA = 500
# El orden de expansión escrito en texto se acorta con más nodos que estos.
MAX_NODOS_EN_ORDEN = 200
# De las notas "Entrada ignorada" de UCS (una por cada nodo cuyo costo mejora, así que
# crecen con la entrada) se muestran tantas; una línea cuenta el resto.
MAX_ENTRADAS_IGNORADAS_VISIBLES = 5
# Aviso de la rama sin ruta cuando el algoritmo no dejó la nota de que no existe.
AVISO_SIN_RUTA = "No se encontró una ruta del inicio al objetivo."

# Problemas sobre los que se busca (la optimización tiene su propio flujo).
ProblemaDeBusqueda = ProblemaGrafo | ProblemaLaberinto
# Extremo de una búsqueda: un nodo (texto), una celda (fila, columna) o nada.
Extremo = str | tuple[int, int] | None


# ---------------------------------------------------------------------------
# Texto seguro para markdown
# ---------------------------------------------------------------------------

# CommonMark permite escapar con una barra cualquier signo ASCII. Aquí van los que
# Streamlit interpretaría dentro de una frase: énfasis, código, enlaces, matemática
# ($...$), HTML, tablas, tachado y entidades (&amp;).
_ESCAPES = {ord(signo): "\\" + signo for signo in "\\`*_[]$<>#|~&"}
_SALTOS_DE_LINEA = re.compile(r"[\r\n\v\f\x85\u2028\u2029]+")
# ``:nombre:`` y ``:color[...]`` son atajos de Streamlit; "Ruta: A" (con espacio) no lo es.
_DOS_PUNTOS = re.compile(r":(?=\S)")
# Al inicio del texto, "- x", "+ x", "1. x" y "1) x" abrirían una lista.
_MARCA_DE_LISTA = re.compile(r"^(?:([-+])|([0-9]+)([.)]))")


def markdown_seguro(texto: object) -> str:
    """``texto`` con los caracteres especiales de markdown escapados, para mostrarlo tal cual.

    Es el ÚNICO camino para poner texto del usuario (nombres de nodos o de archivos,
    mensajes, rutas) en una llamada que interpreta markdown. Un nombre corriente
    (``A``, ``Ñandú``, ``con espacio``, ``(0, 0)``) queda igual. Los saltos de línea pasan a
    espacios: un nombre no puede abrir otro bloque. Pensado para texto dentro de una frase
    (los espacios sobrantes al inicio no se tocan).
    """
    seguro = _SALTOS_DE_LINEA.sub(" ", str(texto)).translate(_ESCAPES)
    seguro = _DOS_PUNTOS.sub(r"\\:", seguro)
    return _MARCA_DE_LISTA.sub(_escapar_marca_de_lista, seguro)


def _escapar_marca_de_lista(coincidencia: re.Match) -> str:
    signo, digitos, puntuacion = coincidencia.groups()
    return "\\" + signo if signo else f"{digitos}\\{puntuacion}"


def _plural(cantidad: int, singular: str, plural: str) -> str:
    return f"{cantidad} {singular if cantidad == 1 else plural}"


@contextmanager
def aislar_fallos(descripcion: str):
    """Si el bloque lanza una excepción, muestra un error genérico y la pantalla sigue.

    Solo atrapa ``Exception``: ``st.stop`` y ``st.rerun`` lanzan ``BaseException``.
    El detalle técnico va al registro, no a la pantalla.
    """
    try:
        yield
    except Exception:
        LOG.exception("No se pudo %s", descripcion)
        st.error(f"No se pudo {descripcion}.")


# ---------------------------------------------------------------------------
# Archivos: ejemplos, subidos y barra lateral
# ---------------------------------------------------------------------------

def nombre_unico(nombre: str, ocupados: set[str]) -> str:
    """``nombre`` o, si ya está ocupado, ``base (2).ext``, ``base (3).ext``..."""
    if nombre not in ocupados:
        return nombre
    base, extension = os.path.splitext(nombre)
    numero = 2
    while f"{base} ({numero}){extension}" in ocupados:
        numero += 1
    return f"{base} ({numero}){extension}"


def olvidar_ejecucion(archivo: str) -> None:
    """Descarta la última ejecución si es de ``archivo`` (su contenido cambió o se retiró)."""
    ultima = st.session_state.get("ultima_ejecucion")
    if ultima and ultima.get("archivo") == archivo:
        del st.session_state["ultima_ejecucion"]


def sincronizar_subidos(subidos: list, ejemplos: list[str]) -> None:
    """Carga cada archivo subido una sola vez y retira los que se quitaron del cargador.

    ``st.session_state["archivos"]`` guarda ``{nombre: ResultadoCarga}``. Un archivo con el
    nombre de un ejemplo, o de otro subido, recibe un nombre distinto (``nombre_unico``) para
    no confundirse con él. ``st.session_state["_ids_subidos"]`` recuerda qué archivos vinieron
    del cargador (``{nombre: file_id}``): solo esos se retiran o se recargan.
    """
    archivos = st.session_state.setdefault("archivos", {})
    cargados = st.session_state.setdefault("_ids_subidos", {})
    ocupados = set(ejemplos) | (set(archivos) - set(cargados))
    actuales = {}
    for subido in subidos or []:
        nombre = nombre_unico(subido.name, ocupados)
        ocupados.add(nombre)
        actuales[nombre] = subido

    for nombre in [nombre for nombre in cargados if nombre not in actuales]:
        del cargados[nombre]
        archivos.pop(nombre, None)
        olvidar_ejecucion(nombre)
    for nombre, subido in actuales.items():
        if cargados.get(nombre) != subido.file_id:  # nuevo, o el mismo nombre con otro contenido
            archivos[nombre] = cargar_archivo(subido.name, subido.getvalue())
            cargados[nombre] = subido.file_id
            olvidar_ejecucion(nombre)


def barra_lateral() -> str:
    """Barra lateral: sube archivos y elige cuál analizar. Devuelve el nombre elegido."""
    ejemplos = listar_ejemplos()
    with st.sidebar:
        st.header("Archivos")
        subidos = st.file_uploader(
            "Sube archivos JSON",
            type=[extension.lstrip(".") for extension in EXTENSIONES_ADMITIDAS],
            accept_multiple_files=True,
            key="subidos",
            help="Un grafo, un árbol, un laberinto o una función de optimización.",
        )
        sincronizar_subidos(subidos, ejemplos)
        opciones = [NINGUNO, *ejemplos, *st.session_state["archivos"]]
        return st.selectbox("Archivo a analizar", opciones, key="archivo")


def obtener_carga(archivo: str) -> ResultadoCarga | None:
    """Resultado de cargar ``archivo`` (subido o ejemplo); ``None`` si no existe."""
    subidos = st.session_state["archivos"]
    if archivo in subidos:
        return subidos[archivo]
    if archivo in listar_ejemplos():
        return cargar_ejemplo(archivo)
    return None


# ---------------------------------------------------------------------------
# Incidencias y resumen del archivo
# ---------------------------------------------------------------------------

def texto_de_incidencia(incidencia: Incidencia) -> str:
    """Mensaje de una incidencia, con su ubicación y su sugerencia, listo para markdown."""
    texto = markdown_seguro(incidencia.mensaje)
    if incidencia.ubicacion:
        texto = f"**{markdown_seguro(incidencia.ubicacion)}**: {texto}"
    if incidencia.sugerencia:
        texto += f"\n\nSugerencia: {markdown_seguro(incidencia.sugerencia)}"
    return texto


def mostrar_incidencias(incidencias: list[Incidencia]) -> None:
    """Los errores en rojo y las advertencias en amarillo."""
    for incidencia in incidencias:
        mostrar = st.error if incidencia.severidad == "error" else st.warning
        mostrar(texto_de_incidencia(incidencia))


def _contar_aristas(problema: ProblemaGrafo) -> int:
    entradas = [
        (origen, destino)
        for origen, vecinos in problema.adyacencia.items()
        for destino in vecinos
    ]
    if problema.dirigido:
        return len(entradas)
    return len({frozenset(arista) for arista in entradas})


def describir_problema(problema: Problema) -> str:
    """Una línea que dice qué se detectó en el archivo."""
    if isinstance(problema, ProblemaGrafo):
        tipo = "Árbol" if problema.tipo == "arbol" else "Grafo"
        direccion = "dirigido" if problema.dirigido else "no dirigido"
        costos = "con costos" if problema.ponderado else "sin costos"
        nodos = _plural(len(problema.adyacencia), "nodo", "nodos")
        aristas = _plural(_contar_aristas(problema), "arista", "aristas")
        return f"{tipo} {direccion} {costos}: {nodos} y {aristas}."
    if isinstance(problema, ProblemaLaberinto):
        ancho = max((len(fila) for fila in problema.matriz), default=0)
        filas = _plural(len(problema.matriz), "fila", "filas")
        return f"Laberinto de {filas} por {_plural(ancho, 'columna', 'columnas')}."
    meta = "maximizar" if problema.objetivo == "max" else "minimizar"
    variables = _plural(len(problema.variables), "variable", "variables")
    return f"Función a {meta}, con {variables}."


# ---------------------------------------------------------------------------
# Inicio, objetivo y algoritmos
# ---------------------------------------------------------------------------

def elegir_nodos(archivo: str, problema: ProblemaGrafo) -> tuple[Extremo, Extremo]:
    """Listas desplegables de inicio y objetivo. Vacías (sin elegir) si el archivo no los trae."""
    nodos = list(problema.adyacencia)
    posicion = {nodo: indice for indice, nodo in enumerate(nodos)}
    for etiqueta, declarado in (("inicial", problema.inicio), ("objetivo", problema.objetivo)):
        if declarado is not None and declarado not in posicion:
            st.warning(
                f"El nodo {etiqueta} del archivo ({markdown_seguro(declarado)}) no existe "
                "en el grafo; elige uno de la lista."
            )
    columnas = st.columns(2)
    elegidos = []
    for columna, rol, etiqueta, declarado in (
        (columnas[0], "inicio", "Nodo inicial", problema.inicio),
        (columnas[1], "objetivo", "Nodo objetivo", problema.objetivo),
    ):
        with columna:
            elegidos.append(
                st.selectbox(
                    etiqueta,
                    nodos,
                    index=posicion.get(declarado),
                    placeholder="Elige un nodo",
                    key=f"{rol}::{archivo}",
                )
            )
    return elegidos[0], elegidos[1]


def _celda_por_defecto(
    declarada: Extremo, esquina: tuple[int, int], tamano: tuple[int, int], rol: str
) -> tuple[int, int]:
    """La celda del archivo si cabe en la matriz (``tamano`` = filas, columnas); si no,
    ``esquina`` (con un aviso)."""
    filas, columnas = tamano
    if declarada is None:
        return esquina
    fila, columna = declarada
    if 0 <= fila < filas and 0 <= columna < columnas:
        return declarada
    st.warning(
        f"El {rol} del archivo ({fila}, {columna}) está fuera del laberinto; "
        f"se usa {esquina} y puedes cambiarlo."
    )
    return esquina


def elegir_celdas(archivo: str, problema: ProblemaLaberinto) -> tuple[Extremo, Extremo]:
    """Campos numéricos de fila y columna del inicio y del objetivo.

    Sin ``inicio``/``objetivo`` en el archivo: la esquina superior izquierda y la inferior
    derecha. Si el archivo trae una celda fuera de la matriz se avisa y se usa la esquina.
    """
    filas = len(problema.matriz)
    columnas = max(len(fila) for fila in problema.matriz)
    esquina_final = (filas - 1, columnas - 1)
    inicio = _celda_por_defecto(problema.inicio, (0, 0), (filas, columnas), "inicio")
    objetivo = _celda_por_defecto(problema.objetivo, esquina_final, (filas, columnas), "objetivo")
    campos = st.columns(4)
    valores = {}
    for campo, nombre, etiqueta, maximo, valor in (
        (campos[0], "inicio_fila", "Inicio: fila", filas - 1, inicio[0]),
        (campos[1], "inicio_col", "Inicio: columna", columnas - 1, inicio[1]),
        (campos[2], "objetivo_fila", "Objetivo: fila", filas - 1, objetivo[0]),
        (campos[3], "objetivo_col", "Objetivo: columna", columnas - 1, objetivo[1]),
    ):
        with campo:
            valores[nombre] = st.number_input(
                etiqueta,
                min_value=0,
                max_value=maximo,
                value=valor,
                step=1,
                key=f"{nombre}::{archivo}",
            )
    return (
        _como_celda(valores["inicio_fila"], valores["inicio_col"]),
        _como_celda(valores["objetivo_fila"], valores["objetivo_col"]),
    )


def _como_celda(fila: object, columna: object) -> Extremo:
    """``(fila, columna)``, o ``None`` si falta alguna (el campo se vació)."""
    return None if fila is None or columna is None else (fila, columna)


def elegir_extremos(archivo: str, problema: ProblemaDeBusqueda) -> tuple[Extremo, Extremo]:
    """Inicio y objetivo elegidos: nodos de una lista en un grafo, celdas en un laberinto."""
    if isinstance(problema, ProblemaGrafo):
        return elegir_nodos(archivo, problema)
    return elegir_celdas(archivo, problema)


def mostrar_vista_previa(problema: ProblemaLaberinto, inicio: Extremo, objetivo: Extremo) -> None:
    """El laberinto sin resultados, con el inicio y el objetivo elegidos."""
    with aislar_fallos("dibujar la vista previa del laberinto"):
        st.pyplot(dibujar_laberinto(problema, None, inicio, objetivo))


def tiene_costos_negativos(problema: ProblemaDeBusqueda) -> bool:
    """El problema es un grafo con alguna arista de costo negativo (un laberinto no las tiene)."""
    return isinstance(problema, ProblemaGrafo) and problema.tiene_costos_negativos


def opciones_de_algoritmos(
    espacio: EspacioBusqueda, objetivo: Extremo, costos_negativos: bool
) -> list[str]:
    """Algoritmos del registro que se pueden ejecutar: los que no necesitan h(n) y los que sí
    cuando el espacio la tiene para ``objetivo``; con ``costos_negativos`` se quitan además
    los que solo son correctos con costos no negativos (UCS, Greedy y A*)."""
    return [
        nombre
        for nombre, algoritmo in ALGORITMOS.items()
        if (not algoritmo.requiere_heuristica or espacio.tiene_heuristica(objetivo))
        and not (costos_negativos and algoritmo.requiere_costos_no_negativos)
    ]


def elegir_algoritmos(archivo: str, opciones: list[str]) -> list[str]:
    """Casillas de algoritmos (todos marcados al principio), en el orden del registro."""
    elegidos = st.multiselect(
        "Algoritmos", opciones, default=opciones, key=f"algoritmos::{archivo}"
    )
    return [nombre for nombre in ALGORITMOS if nombre in elegidos]


# ---------------------------------------------------------------------------
# Ejecución y resultados
# ---------------------------------------------------------------------------

def ejecutar_algoritmos(
    espacio: EspacioBusqueda, inicio: Extremo, objetivo: Extremo, algoritmos: list[str]
) -> dict[str, ResultadoBusqueda | None]:
    """Corre cada algoritmo por separado; el que falla queda en ``None`` y los demás siguen."""
    resultados: dict[str, ResultadoBusqueda | None] = {}
    for nombre in algoritmos:
        try:
            resultados[nombre] = ALGORITMOS[nombre].funcion(espacio, inicio, objetivo)
        except Exception:
            LOG.exception("Falló el algoritmo %s", nombre)
            resultados[nombre] = None
    return resultados


def mostrar_notas(notas: list[str]) -> None:
    """Las notas del algoritmo como avisos informativos, con las entradas ignoradas acotadas.

    Las notas "Entrada ignorada" de UCS son una por cada nodo cuyo costo mejora, y su
    número crece con la entrada: sin tope llenarían la pantalla de cajas. Se muestran
    solo las primeras ``MAX_ENTRADAS_IGNORADAS_VISIBLES`` y una línea cuenta el resto.
    Las demás notas (la de costos, la del tope de pasos, las de entradas inválidas) son
    pocas: se muestran todas, primero y en su orden.
    """
    propias = [nota for nota in notas if not nota.startswith(PREFIJO_ENTRADA_IGNORADA)]
    ignoradas = [nota for nota in notas if nota.startswith(PREFIJO_ENTRADA_IGNORADA)]
    for nota in propias + ignoradas[:MAX_ENTRADAS_IGNORADAS_VISIBLES]:
        st.info(markdown_seguro(nota))
    resto = len(ignoradas) - MAX_ENTRADAS_IGNORADAS_VISIBLES
    if resto > 0:
        st.caption(f"… y {_plural(resto, 'entrada ignorada', 'entradas ignoradas')} más")


def mostrar_ruta(res: ResultadoBusqueda, espacio: EspacioBusqueda) -> None:
    """La ruta (o el aviso de que no existe), sus cifras y las notas del algoritmo."""
    notas = list(res.notas)
    if res.encontrada and res.ruta:
        ruta = " → ".join(markdown_seguro(espacio.nombre(estado)) for estado in res.ruta)
        st.success(f"Ruta: {ruta}")
    else:
        # Esta rama tiene su propio aviso: la nota de que no existe ruta si el algoritmo la
        # dejó, o uno genérico (búsqueda interrumpida, entrada inválida). Las demás notas
        # van abajo, al mismo nivel que cuando hay ruta.
        st.warning(markdown_seguro(NOTA_SIN_RUTA if NOTA_SIN_RUTA in notas else AVISO_SIN_RUTA))
        notas = [nota for nota in notas if nota != NOTA_SIN_RUTA]
    cifras = [f"**Expansiones:** {res.expansiones}", f"**Generados:** {res.generados}"]
    if res.costo is not None:
        cifras.insert(0, f"**Costo:** {res.costo:g}")
    st.markdown(" · ".join(cifras))
    mostrar_notas(notas)


def mostrar_orden(res: ResultadoBusqueda, espacio: EspacioBusqueda) -> None:
    """Orden en que se expandieron los estados (acortado si son muchos)."""
    if not res.orden_expansion:
        return
    visibles = res.orden_expansion[:MAX_NODOS_EN_ORDEN]
    orden = " → ".join(markdown_seguro(espacio.nombre(estado)) for estado in visibles)
    resto = len(res.orden_expansion) - len(visibles)
    if resto > 0:
        orden += f" … y {resto} más"
    st.markdown(f"**Orden de expansión:** {orden}")


def mostrar_tabla(res: ResultadoBusqueda, espacio: EspacioBusqueda) -> None:
    """Tabla de iteraciones, recortada a ``MAX_FILAS_TABLA`` filas con aviso."""
    if not res.pasos:
        st.caption("La búsqueda no llegó a iterar.")
        return
    tabla, recortada = pasos_a_dataframe(res, espacio, MAX_FILAS_TABLA)
    st.dataframe(tabla, hide_index=True)
    if recortada:
        st.info(
            f"La tabla muestra solo las primeras {MAX_FILAS_TABLA} de {len(res.pasos)} "
            "iteraciones; el algoritmo se ejecutó completo."
        )


def mostrar_grafica(
    res: ResultadoBusqueda, problema: ProblemaDeBusqueda, inicio: Extremo, objetivo: Extremo
) -> None:
    """Dibujo del grafo o del laberinto con la ruta y el orden de expansión."""
    if isinstance(problema, ProblemaGrafo):
        figura = dibujar_grafo(problema, res, inicio, objetivo)
    else:
        figura = dibujar_laberinto(problema, res, inicio, objetivo)
    st.pyplot(figura)


def mostrar_algoritmo(
    nombre: str,
    res: ResultadoBusqueda | None,
    problema: ProblemaDeBusqueda,
    espacio: EspacioBusqueda,
    inicio: Extremo,
    objetivo: Extremo,
) -> None:
    """Contenido de la pestaña de un algoritmo; cada bloque falla por separado."""
    seguro = markdown_seguro(nombre)
    if res is None:
        st.error(f"No se pudo ejecutar {seguro} con este archivo.")
        return
    with aislar_fallos(f"mostrar la ruta de {seguro}"):
        mostrar_ruta(res, espacio)
    with aislar_fallos(f"mostrar el orden de búsqueda de {seguro}"):
        mostrar_orden(res, espacio)
    with aislar_fallos(f"mostrar la tabla de iteraciones de {seguro}"):
        mostrar_tabla(res, espacio)
    with aislar_fallos(f"dibujar la gráfica de {seguro}"):
        mostrar_grafica(res, problema, inicio, objetivo)


def mostrar_ultima_ejecucion(
    archivo: str,
    firma: tuple,
    problema: ProblemaDeBusqueda,
    espacio: EspacioBusqueda,
    inicio: Extremo,
    objetivo: Extremo,
) -> None:
    """Muestra la última ejecución solo si es de este archivo y de esta selección."""
    ultima = st.session_state.get("ultima_ejecucion")
    if not ultima or ultima["archivo"] != archivo or ultima["firma"] != firma:
        return
    resultados = ultima["resultados"]
    st.subheader("Resultados")
    pestanas = st.tabs(list(resultados))
    for pestana, (nombre, res) in zip(pestanas, resultados.items()):
        with pestana:
            mostrar_algoritmo(nombre, res, problema, espacio, inicio, objetivo)


# ---------------------------------------------------------------------------
# Pantalla
# ---------------------------------------------------------------------------

def pantalla_de_busqueda(archivo: str, problema: ProblemaDeBusqueda) -> None:
    """Elegir inicio, objetivo y algoritmos; ejecutar; ver los resultados."""
    espacio = crear_espacio(problema)
    inicio, objetivo = elegir_extremos(archivo, problema)
    if isinstance(problema, ProblemaLaberinto):
        mostrar_vista_previa(problema, inicio, objetivo)
    opciones = opciones_de_algoritmos(espacio, objetivo, tiene_costos_negativos(problema))
    algoritmos = elegir_algoritmos(archivo, opciones)

    incidencias = validar_seleccion(problema, inicio, objetivo)
    mostrar_incidencias(incidencias)
    if not algoritmos:
        st.warning("Elige al menos un algoritmo para poder ejecutar.")
    bloqueado = not algoritmos or any(i.severidad == "error" for i in incidencias)

    firma = (inicio, objetivo, tuple(algoritmos))
    if st.button("Ejecutar", type="primary", disabled=bloqueado) and not bloqueado:
        st.session_state["ultima_ejecucion"] = {
            "archivo": archivo,
            "firma": firma,
            "resultados": ejecutar_algoritmos(espacio, inicio, objetivo, algoritmos),
        }
    mostrar_ultima_ejecucion(archivo, firma, problema, espacio, inicio, objetivo)


def pantalla() -> None:
    """Pantalla completa: barra lateral, resumen del archivo, incidencias y búsqueda."""
    st.title("Algoritmos de búsqueda")
    archivo = barra_lateral()
    if archivo == NINGUNO:
        st.info("Elige un ejemplo o sube un archivo JSON en la barra lateral para empezar.")
        return
    carga = obtener_carga(archivo)
    if carga is None:
        st.error("No se encontró el archivo elegido.")
        return
    if carga.problema is not None:
        st.caption(f"{markdown_seguro(archivo)}: {describir_problema(carga.problema)}")
    mostrar_incidencias(carga.incidencias)
    if not carga.ok:
        return
    if isinstance(carga.problema, ProblemaOptimizacion):
        st.info(
            "Las funciones de optimización se resolverán con el algoritmo genético, "
            "que llega en una etapa posterior."
        )
        return
    pantalla_de_busqueda(archivo, carga.problema)


def main() -> None:
    """Punto de entrada: configura la página y dibuja la pantalla sin dejar escapar errores."""
    st.set_page_config(page_title="Integradora IA", layout="wide")
    try:
        pantalla()
    except Exception as error:  # la demo no puede mostrar un traceback
        LOG.exception("Error inesperado en la aplicación")
        st.error(
            f"Ocurrió un error inesperado ({type(error).__name__}). "
            "Vuelve a elegir el archivo o recarga la página."
        )


main()
