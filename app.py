"""Aplicación Streamlit: búsqueda en grafos, árboles y laberintos (Experimento A).

Este archivo solo orquesta la pantalla; ningún algoritmo ni regla vive aquí. Cada bloque de la
pantalla es una función pequeña, para que las etapas siguientes (genético) añadan bloques sin
reescribir los que ya existen.

El flujo, en el orden de la pantalla: resumen e incidencias del archivo, inicio y objetivo,
"Información detectada", las dos preguntas, la recomendación del sistema experto (con las
reglas activadas), la lista de algoritmos (por defecto, los recomendados), las advertencias de
la selección, el botón Ejecutar y los resultados (una pestaña por algoritmo y, con dos o más,
la pestaña "Comparativa"). Cada recarga vuelve a analizar el archivo y a consultar al sistema
experto: entre recargas solo se guardan la última ejecución y la última recomendación de cada
archivo (para saber cuándo reiniciar la lista de algoritmos).

Reglas que atraviesan todo el archivo:

* **Texto del usuario** (nombres de nodos, de archivos, mensajes de incidencias, la ruta)
  que pasa por una llamada que interpreta markdown (``st.success``, ``st.markdown``,
  ``st.caption``...) se escapa con ``markdown_seguro``: un nodo llamado ``$\\foo$`` o
  ``**x**`` se ve tal cual y no como matemática o negritas.
* **Nunca un traceback**: cada algoritmo, cada tabla y cada gráfica se aíslan con
  ``try/except Exception`` (jamás ``BaseException``: ``st.stop`` y ``st.rerun`` la usan),
  y todo ``main()`` va envuelto una vez más.
* **Una sola ejecución guardada**: ``st.session_state["ultima_ejecucion"]`` guarda la última
  corrida (con la inferencia que la recomendó) y solo se muestra mientras coincidan el archivo
  y la firma actual (inicio, objetivo, algoritmos, respuestas y casilla de heurística), de
  modo que cualquier otro widget ni la borra ni muestra resultados obsoletos.
* **Si el sistema experto falla**, se avisa con un error corto y la pantalla se comporta como
  antes de tenerlo: se ofrecen y se marcan todos los algoritmos que admite el archivo.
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
from integradora.comparativa.explicacion import REGLAS_POR_ID, explicar
from integradora.comparativa.tabla import ejecutar_comparativa, tabla_comparativa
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
    ProblemaPaisaje,
    ResultadoCarga,
)
from integradora.datos.validador import validar_seleccion
from integradora.experto.hechos import OPCIONES_META, Hechos, analizar
from integradora.experto.motor import PRIORIDADES, ResultadoInferencia, inferir
from integradora.visual.grafo import dibujar_grafo
from integradora.visual.laberinto import dibujar_laberinto

LOG = logging.getLogger("integradora.app")

# Opción de la lista de archivos cuando no hay ninguno elegido.
NINGUNO = "(ninguno)"
# Última pestaña de los resultados, cuando se ejecutan dos o más algoritmos.
PESTANA_COMPARATIVA = "Comparativa"
# Las tablas de iteraciones muestran como mucho tantas filas (el algoritmo corre completo).
MAX_FILAS_TABLA = 500
# El orden de expansión escrito en texto se acorta con más nodos que estos.
MAX_NODOS_EN_ORDEN = 200
# De las notas "Entrada ignorada" de UCS (una por cada nodo cuyo costo mejora, así que
# crecen con la entrada) se muestran tantas; una línea cuenta el resto.
MAX_ENTRADAS_IGNORADAS_VISIBLES = 5
# Aviso de la rama sin ruta cuando el algoritmo no dejó la nota de que no existe.
AVISO_SIN_RUTA = "No se encontró una ruta del inicio al objetivo."

# Respuestas con las que arrancan las preguntas, y cómo se leen los códigos del motor.
META_POR_DEFECTO = "menor_costo"
PRIORIDAD_POR_DEFECTO = "garantia"
ETIQUETAS_META = {
    "ruta_cualquiera": "Cualquier ruta",
    "menos_pasos": "La ruta con menos pasos",
    "menor_costo": "La ruta de menor costo",
    "evaluar_heuristica": "Evaluar la heurística",
}
ETIQUETAS_PRIORIDAD = {"velocidad": "Rapidez", "garantia": "Garantía de ruta óptima"}
# Lo que la regla marca cuando recomienda un algoritmo que otra regla excluyó.
SIN_EFECTO = "(sin efecto: el algoritmo quedó excluido)"
# Sin ningún recomendado: cada situación tiene su propio aviso.
AVISO_SIN_RECOMENDACION_POR_COSTOS_NEGATIVOS = (
    "Sin recomendación: con costos negativos ningún algoritmo ofrece la garantía de menor "
    "costo: UCS, Greedy y A* quedan excluidos; elige uno de los compatibles (BFS y DFS no la "
    "garantizan)."
)
AVISO_SIN_RECOMENDACION = (
    "Sin recomendación: ninguna regla recomienda un algoritmo para esta combinación (ruta "
    "cualquiera con garantía); elige uno de los compatibles o cambia la prioridad a rapidez."
)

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
        texto = f"Laberinto de {filas} por {_plural(ancho, 'columna', 'columnas')}"
        recto, diagonal = problema.costo_movimiento, problema.costo_de_diagonal
        if problema.movimientos == 8 and diagonal != recto:
            texto += f", con 8 movimientos (recto {recto:g}, diagonal {diagonal:g})"
        elif problema.movimientos == 8:
            texto += ", con 8 movimientos" + (f" de costo {recto:g}" if recto != 1 else "")
        elif recto != 1:
            texto += f", con costo {recto:g} por movimiento"
        return texto + "."
    if isinstance(problema, ProblemaPaisaje):
        estados = _plural(problema.n, "estado", "estados")
        return (
            f"Paisaje discreto de {estados} (dominio de {problema.dominio_min:g} a "
            f"{problema.dominio_max:g}, paso {problema.paso:g})."
        )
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
    los que se excluyen con costos negativos (UCS y A*, que lo exigen, y Greedy, por
    decisión de diseño)."""
    return [
        nombre
        for nombre, algoritmo in ALGORITMOS.items()
        if (not algoritmo.requiere_heuristica or espacio.tiene_heuristica(objetivo))
        and not (costos_negativos and algoritmo.requiere_costos_no_negativos)
    ]


def algoritmos_ofrecidos(
    opciones: list[str], inferencia: ResultadoInferencia | None
) -> tuple[list[str], list[str]]:
    """Qué se ofrece y qué va marcado: ``(opciones, por_defecto)``, en el orden del registro.

    Con inferencia se ofrece lo que el motor da por compatible (y que se puede ejecutar), y
    va marcado lo recomendado: puede no haber ninguno. Sin ella (el motor falló), todo.
    """
    if inferencia is None:
        return opciones, opciones
    ofrecidos = [nombre for nombre in opciones if nombre in inferencia.compatibles]
    return ofrecidos, [nombre for nombre in ofrecidos if nombre in inferencia.recomendados]


def elegir_algoritmos(archivo: str, opciones: list[str], por_defecto: list[str]) -> list[str]:
    """Casillas de algoritmos, en el orden del registro.

    Si cambian las opciones o los marcados por defecto (otro objetivo, otra respuesta, la
    casilla de heurística), la lista vuelve a la nueva recomendación; si no cambian, se
    conserva lo que el usuario marcó. Streamlit (1.65) no lo hace solo: con una ``key`` la
    identidad del widget no incluye ``options`` ni ``default``, y la selección vieja se
    quedaría (e incluso se reasignaría por posición a otras opciones). Por eso se recuerda
    la última recomendación y, cuando cambia, se asigna la nueva al estado del widget (la vía
    de Streamlit para cambiar un valor desde el código, que también actualiza lo que ve el
    usuario). Esa asignación y ``default`` no pueden ir juntos: en esa recarga no se pasa.
    """
    clave = f"algoritmos::{archivo}"
    recomendacion = (tuple(opciones), tuple(por_defecto))
    cambio = st.session_state.get(f"recomendacion::{archivo}") != recomendacion
    if cambio:
        st.session_state[clave] = list(por_defecto)
        st.session_state[f"recomendacion::{archivo}"] = recomendacion
    elegidos = st.multiselect(
        "Algoritmos",
        opciones,
        default=None if cambio else por_defecto,
        key=clave,
        help="Van marcados los recomendados; puedes cambiarlos.",
    )
    return [nombre for nombre in ALGORITMOS if nombre in elegidos]


# ---------------------------------------------------------------------------
# Sistema experto: información detectada, preguntas y recomendación
# ---------------------------------------------------------------------------

def hechos_segun_la_casilla(hechos: Hechos, usar_heuristica: bool) -> Hechos:
    """Los hechos que se le dan al motor: una copia, sin tocar los de ``analizar``.

    Con la casilla desmarcada el problema se trata como un archivo sin h(n): lo que ``analizar``
    deja vacío en ese caso (que la h corresponda al objetivo y sea admisible) queda vacío.
    """
    usados = dict(hechos)
    if not usar_heuristica:
        usados.update(
            heuristica_disponible=False,
            heuristica_corresponde_al_objetivo=None,
            heuristica_admisible=None,
        )
    return usados


def texto_de_hechos(hechos: Hechos) -> str:
    """``costos ✔, heurística ✘, dirigido ✔``: lo que el motor sabe del problema."""
    def marca(nombre: str) -> str:
        return "✔" if hechos.get(nombre) is True else "✘"

    return (
        f"costos {marca('ponderado')}, heurística {marca('heuristica_disponible')}, "
        f"dirigido {marca('dirigido')}"
    )


def elegir_usar_heuristica(archivo: str, hechos: Hechos) -> bool:
    """Casilla para no usar la h(n) del archivo; solo existe si el archivo la declara."""
    if hechos.get("heuristica_disponible") is not True:
        return True
    return st.checkbox(
        "Usar la heurística h(n) del archivo",
        value=True,
        key=f"usar_heuristica::{archivo}",
        help="Desmárcala para ver qué recomienda el sistema experto sin h(n): "
        "Greedy y A* quedan excluidos.",
    )


def hacer_preguntas(archivo: str, tipo: str) -> tuple[str, str]:
    """Las dos preguntas: ``(meta, prioridad)`` con los códigos del motor."""
    metas = OPCIONES_META[tipo]
    st.subheader("Preguntas")
    columna_meta, columna_prioridad = st.columns(2)
    with columna_meta:
        meta = st.radio(
            "¿Qué quieres resolver?",
            metas,
            index=metas.index(META_POR_DEFECTO) if META_POR_DEFECTO in metas else 0,
            format_func=lambda codigo: ETIQUETAS_META.get(codigo, codigo),
            key=f"meta::{archivo}",
        )
    with columna_prioridad:
        prioridad = st.radio(
            "¿Prefieres rapidez o garantía de ruta óptima?",
            PRIORIDADES,
            index=PRIORIDADES.index(PRIORIDAD_POR_DEFECTO),
            format_func=lambda codigo: ETIQUETAS_PRIORIDAD.get(codigo, codigo),
            key=f"prioridad::{archivo}",
        )
    return meta, prioridad


def consultar_experto(
    archivo: str, problema: ProblemaDeBusqueda, objetivo: Extremo
) -> tuple[ResultadoInferencia | None, tuple]:
    """Información detectada, preguntas y recomendación. Devuelve ``(inferencia, respuestas)``.

    Cada recarga analiza el archivo de nuevo para el objetivo elegido (sin caché: depende del
    objetivo y es barata). ``respuestas`` es ``(meta, prioridad, usar_heuristica)``, lo que
    la firma de la ejecución necesita. Si el análisis o el motor fallan, avisa y devuelve
    ``None`` en lugar de la inferencia.
    """
    hechos = None
    with aislar_fallos("analizar el archivo para el sistema experto"):
        hechos = analizar(problema, objetivo)
    if hechos is None:
        st.caption("Se ofrecen todos los algoritmos que admite el archivo.")
        return None, (None, None, True)

    # La línea de "Información detectada" se escribe al final, con los hechos tal como los usó
    # el motor (en un laberinto, con la heurística que deriva R03); la casilla va dentro.
    informacion = st.container()
    with informacion:
        st.subheader("Información detectada")
        linea = st.empty()
        usar_heuristica = elegir_usar_heuristica(archivo, hechos)
    meta, prioridad = hacer_preguntas(archivo, hechos["tipo"])

    usados = hechos_segun_la_casilla(hechos, usar_heuristica)
    inferencia = None
    with aislar_fallos("consultar el sistema experto"):
        inferencia = inferir(usados, meta, prioridad)
    linea.markdown(texto_de_hechos(inferencia.hechos if inferencia else usados))
    if inferencia is None:
        st.caption("Se ofrecen todos los algoritmos que admite el archivo.")
    else:
        mostrar_recomendacion(inferencia)
    return inferencia, (meta, prioridad, usar_heuristica)


def _grupo_de_algoritmos(
    encabezado: str, algoritmos: list[str], advertencias: dict[str, list[str]]
) -> str:
    """Un grupo de la recomendación: cada algoritmo con sus advertencias debajo."""
    lineas = [encabezado, ""]
    for algoritmo in algoritmos:
        lineas.append(f"- {markdown_seguro(algoritmo)}")
        lineas.extend(
            f"  - Aviso: {markdown_seguro(razon)}" for razon in advertencias.get(algoritmo, [])
        )
    return "\n".join(lineas)


def mostrar_recomendacion(inferencia: ResultadoInferencia) -> None:
    """Recomendados, compatibles y excluidos con su razón, y las reglas que lo decidieron."""
    st.subheader("Recomendación")
    otros = [nombre for nombre in inferencia.compatibles if nombre not in inferencia.recomendados]
    for encabezado, algoritmos in (
        ("**Recomendados** (marcados por defecto)", inferencia.recomendados),
        ("**Compatibles**", otros),
    ):
        if algoritmos:
            st.markdown(_grupo_de_algoritmos(encabezado, algoritmos, inferencia.advertencias))
    if inferencia.excluidos:
        lineas = ["**Excluidos**", ""]
        lineas.extend(
            f"- {markdown_seguro(nombre)}: {markdown_seguro(razon)}"
            for nombre, razon in inferencia.excluidos.items()
        )
        st.markdown("\n".join(lineas))
    if not inferencia.recomendados:
        sin_garantia = inferencia.hechos.get("costos_no_negativos") is False
        st.warning(
            markdown_seguro(
                AVISO_SIN_RECOMENDACION_POR_COSTOS_NEGATIVOS
                if sin_garantia
                else AVISO_SIN_RECOMENDACION
            )
        )
    mostrar_traza(inferencia)


def mostrar_traza(inferencia: ResultadoInferencia) -> None:
    """Las reglas activadas: id, condición, conclusión y razón de cada una."""
    with st.expander("Reglas activadas"):
        for traza in inferencia.traza:
            regla = REGLAS_POR_ID.get(traza.regla_id)
            recomendados = regla.efecto.recomendados if regla is not None else ()
            sin_efecto = bool(recomendados) and all(
                nombre in inferencia.excluidos for nombre in recomendados
            )
            marca = f" {SIN_EFECTO}" if sin_efecto else ""
            st.markdown(
                f"**{traza.regla_id}**{marca}: "
                f"SI {markdown_seguro(traza.condicion)}, "
                f"ENTONCES {markdown_seguro(traza.conclusion)}.  \n"
                f"Razón: {markdown_seguro(traza.razon)}"
            )


# ---------------------------------------------------------------------------
# Ejecución y resultados
# ---------------------------------------------------------------------------

def ejecutar_algoritmos(
    espacio: EspacioBusqueda, inicio: Extremo, objetivo: Extremo, algoritmos: list[str]
) -> dict[str, ResultadoBusqueda | None]:
    """Corre cada algoritmo por separado; el que falla queda en ``None`` y los demás siguen.

    Con dos o más se usa ``ejecutar_comparativa`` (uno por uno), que además mide el tiempo de
    cada uno para la pestaña "Comparativa"; con uno solo no hay con qué comparar y se corre
    directo, sin cronometrar.
    """
    resultados: dict[str, ResultadoBusqueda | None] = {}
    for nombre in algoritmos:
        try:
            if len(algoritmos) >= 2:
                resultados[nombre] = ejecutar_comparativa(espacio, inicio, objetivo, [nombre])[0]
            else:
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


def mostrar_comparativa(
    resultados: list[ResultadoBusqueda], inferencia: ResultadoInferencia | None
) -> None:
    """La tabla comparativa y su explicación, un párrafo por bloque de markdown."""
    with aislar_fallos("mostrar la tabla comparativa"):
        st.dataframe(tabla_comparativa(resultados), hide_index=True)
    with aislar_fallos("explicar la comparativa"):
        for parrafo in explicar(resultados, inferencia).split("\n\n"):
            st.markdown(markdown_seguro(parrafo))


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
    # La comparativa solo usa lo que salió bien, y necesita al menos dos resultados.
    comparables = [res for res in resultados.values() if res is not None]
    con_comparativa = len(comparables) >= 2
    st.subheader("Resultados")
    pestanas = st.tabs([*resultados, PESTANA_COMPARATIVA] if con_comparativa else list(resultados))
    for pestana, (nombre, res) in zip(pestanas, resultados.items()):
        with pestana:
            mostrar_algoritmo(nombre, res, problema, espacio, inicio, objetivo)
    if con_comparativa:
        with pestanas[-1]:
            mostrar_comparativa(comparables, ultima.get("inferencia"))


# ---------------------------------------------------------------------------
# Pantalla
# ---------------------------------------------------------------------------

def pantalla_de_busqueda(archivo: str, problema: ProblemaDeBusqueda) -> None:
    """Elegir inicio, objetivo y algoritmos; ejecutar; ver los resultados."""
    espacio = crear_espacio(problema)
    inicio, objetivo = elegir_extremos(archivo, problema)
    if isinstance(problema, ProblemaLaberinto):
        mostrar_vista_previa(problema, inicio, objetivo)
    inferencia, respuestas = consultar_experto(archivo, problema, objetivo)
    opciones = opciones_de_algoritmos(espacio, objetivo, tiene_costos_negativos(problema))
    opciones, por_defecto = algoritmos_ofrecidos(opciones, inferencia)
    algoritmos = elegir_algoritmos(archivo, opciones, por_defecto)

    incidencias = validar_seleccion(problema, inicio, objetivo)
    mostrar_incidencias(incidencias)
    if not algoritmos:
        st.warning("Elige al menos un algoritmo para poder ejecutar.")
    bloqueado = not algoritmos or any(i.severidad == "error" for i in incidencias)

    # Cambiar una respuesta o la casilla de heurística también deja obsoletos los resultados.
    firma = (inicio, objetivo, tuple(algoritmos), *respuestas)
    if st.button("Ejecutar", type="primary", disabled=bloqueado) and not bloqueado:
        st.session_state["ultima_ejecucion"] = {
            "archivo": archivo,
            "firma": firma,
            "resultados": ejecutar_algoritmos(espacio, inicio, objetivo, algoritmos),
            "inferencia": inferencia,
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
    if isinstance(carga.problema, (ProblemaOptimizacion, ProblemaPaisaje)):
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
