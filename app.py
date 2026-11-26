"""Aplicación Streamlit: búsqueda en grafos, árboles y laberintos (Experimento A) y
optimización de funciones con Hill Climbing y con el algoritmo genético.

Este archivo solo orquesta la pantalla; ningún algoritmo ni regla vive aquí. Cada bloque de la
pantalla es una función pequeña, para añadir bloques sin reescribir los que ya existen.

El flujo, en el orden de la pantalla: resumen e incidencias del archivo, los ajustes del
problema (la dirección del grafo si el archivo no la declara; los movimientos y su costo en un
laberinto), inicio y objetivo, "Información detectada", las dos preguntas, la recomendación del
sistema experto (con las reglas activadas), el "Experimento propuesto" (pregunta, hipótesis,
contrastes y descartes, antes de ejecutar nada), la lista de algoritmos (por defecto, los
recomendados), las advertencias de la selección, el botón Ejecutar y los resultados: una
pestaña por algoritmo con las seis evidencias del manual (gráfica, tabla de iteraciones, orden
de búsqueda, ruta, resumen y condición de terminación) y, con dos o más, la pestaña
"Comparación" (tabla, gráficas, condiciones, conclusión de cinco partes). Cada recarga vuelve a
analizar el archivo y a consultar al sistema experto: entre recargas solo se guardan la última
ejecución y la última recomendación de cada archivo (para saber cuándo reiniciar la lista de
algoritmos). El botón "Reiniciar" de la barra lateral borra todo lo demás sin recargar la
página.

Una función de optimización o un paisaje discreto tiene su propia pantalla
(``pantalla_de_optimizacion``): "Información detectada", la pregunta ¿Maximizar o minimizar?
(por defecto, lo que dice el archivo), la recomendación (Hill Climbing y genético), el experimento
E5, los parámetros del Hill Climbing (laterales, reinicios, iteraciones y paso) y los seis del
genético (por defecto, los del archivo), el número de corridas y Ejecutar. Los parámetros se
validan antes de ejecutar y el trabajo total se limita a ``MAX_EVALUACIONES``. Los resultados son
tres pestañas: "Hill Climbing" y "Genético" (las seis evidencias del manual de cada uno) y
"Comparativa (N corridas)" (tabla por algoritmo, el mejor valor de cada corrida, condiciones y la
conclusión de cinco partes).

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
  y la firma actual (inicio, objetivo, algoritmos, respuestas, casilla de heurística y los
  ajustes del problema), de modo que cualquier otro widget ni la borra ni muestra resultados
  obsoletos.
* **Si el sistema experto falla**, se avisa con un error corto y la pantalla se comporta como
  antes de tenerlo: se ofrecen y se marcan todos los algoritmos que admite el archivo.
"""
import dataclasses
import logging
import math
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
    condicion_de_terminacion,
    formatear_numero,
    pasos_a_dataframe,
)
from integradora.comparativa.explicacion import (
    CRITERIOS,
    REGLAS_POR_ID,
    ConclusionAutomatica,
    conclusion_automatica,
    explicar,
)
from integradora.comparativa.optimizacion import (
    ComparacionOptimizacion,
    comparar_hc_y_genetico,
    conclusion_hc_vs_genetico,
    condiciones_de_hill_climbing,
    tabla_de_resumen,
)
from integradora.comparativa.tabla import (
    Condicion,
    comparables,
    ejecutar_comparativa,
    registro_de_condiciones,
    tabla_comparativa,
)
from integradora.datos.cargador import (
    EXTENSIONES_ADMITIDAS,
    cargar_archivo,
    cargar_ejemplo,
    listar_ejemplos,
)
from integradora.datos.modelos import (
    Incidencia,
    ParametrosGA,
    ParametrosHC,
    Problema,
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ProblemaPaisaje,
    ResultadoCarga,
)
from integradora.datos.validador import validar_seleccion
from integradora.experto.experimentos import Experimento, proponer_experimento
from integradora.experto.hechos import OPCIONES_META, Hechos, analizar
from integradora.experto.motor import PRIORIDADES, ResultadoInferencia, inferir
from integradora.optimizacion.genetico import (
    ResultadoGenetico,
    cambios_del_mejor,
    comparar_corridas,
    condicion_de_terminacion_genetico,
    ejecutar_genetico,
    evaluaciones_esperadas,
    generacion_de_convergencia,
    tabla_genetico,
    texto_de_individuo,
    validar_parametros,
)
from integradora.visual.comparativa import dibujar_desempeno
from integradora.visual.grafo import dibujar_grafo
from integradora.visual.laberinto import dibujar_laberinto
from integradora.optimizacion.hill_climbing import (
    ResultadoHC,
    cambios_del_mejor_hc,
    condicion_de_terminacion_hc,
    ejecutar_hill_climbing,
    evaluaciones_esperadas_hc,
    paso_de_convergencia,
    tabla_hill_climbing,
    validar_parametros_hc,
)
from integradora.visual.optimizacion import (
    dibujar_comparacion_algoritmos,
    dibujar_convergencia,
    dibujar_convergencia_hc,
    dibujar_corridas,
    dibujar_funcion,
    dibujar_trayectoria_hc,
)

LOG = logging.getLogger("integradora.app")

# Opción de la lista de archivos cuando no hay ninguno elegido.
NINGUNO = "(ninguno)"
# Última pestaña de los resultados, cuando se ejecutan dos o más algoritmos.
PESTANA_COMPARATIVA = "Comparación"
# Lo que se pregunta cuando el archivo no declara ``dirigido`` y cuando es un laberinto.
OPCIONES_DIRECCION = ("No dirigido", "Dirigido")
OPCIONES_MOVIMIENTOS = ("4", "8")
AYUDA_MOVIMIENTOS = (
    "Con 8 movimientos se permiten también las diagonales, incluso entre dos paredes que se "
    "tocan por la esquina."
)
# Las seis evidencias que el manual pide por algoritmo, en su orden.
EVIDENCIAS = (
    "Representación gráfica",
    "Tabla de iteraciones",
    "Orden de búsqueda",
    "Ruta objetivo",
    "Resumen de ejecución",
    "Condición de terminación",
)
LEYENDA_DEL_ORDEN = (
    "Nodos expandidos, es decir, extraídos de la frontera (los visitados), en el orden en "
    "que se procesaron."
)
# Criterio de la conclusión según lo que se quiso resolver, y cómo se llama cada uno.
CRITERIO_POR_META = {
    "menor_costo": "costo",
    "menos_pasos": "pasos",
    "ruta_cualquiera": "expansiones",
    "evaluar_heuristica": "expansiones",
}
CRITERIO_POR_DEFECTO = "costo"
ETIQUETAS_CRITERIO = {
    "pasos": "Menos pasos",
    "costo": "Menor costo",
    "expansiones": "Menos nodos expandidos",
    "tiempo": "Menor tiempo",
}
ETIQUETA_DE_LA_EXPLICACION = "Por qué ocurrió (reglas del sistema experto)"
# Optimización: Hill Climbing (el principal) y el algoritmo genético (el contraste).
PESTANA_HC = "Hill Climbing"
PESTANA_GENETICO = "Genético"
OPCIONES_MODO = ("Maximizar", "Minimizar")
META_OPTIMIZAR = "optimizar"
# Las seis evidencias del manual (§8.3) para cada algoritmo de optimización, en su orden. La tercera es, como
# dice el manual para optimización, la secuencia de soluciones: aquí, las mejores que fue dejando.
EVIDENCIAS_GENETICO = (
    "Representación gráfica",
    "Tabla de iteraciones",
    "Secuencia de mejores soluciones",
    "Mejor solución",
    "Resumen de ejecución",
    "Condición de terminación",
)
EVIDENCIAS_HC = EVIDENCIAS_GENETICO
CORRIDAS_POR_DEFECTO = 10
MIN_CORRIDAS = 2  # con una sola corrida no hay con qué comparar
MAX_CORRIDAS = 100
# Tope de trabajo de un clic en Ejecutar: evaluaciones de la función en la corrida y en todas
# las corridas de la comparación. Con ~10 µs por evaluación son unos pocos segundos.
MAX_EVALUACIONES = 500_000
# Lo que ``Reiniciar`` no borra: el archivo elegido y los archivos subidos.
CLAVES_QUE_SOBREVIVEN_AL_REINICIO = frozenset({"archivo", "subidos", "archivos", "_ids_subidos"})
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


def olvidar_ajustes(archivo: str) -> None:
    """Borra el estado de los widgets de ``archivo`` (claves ``<campo>::archivo[::algoritmo]``).

    Se llama cuando el archivo se retira o se vuelve a subir con otro contenido: los campos
    vuelven a lo que dice el archivo nuevo en vez de arrastrar lo que se eligió en el viejo.
    """
    patron = re.compile(rf"[a-z_]+::{re.escape(archivo)}(::.*)?", re.DOTALL)
    for clave in [clave for clave in st.session_state.keys() if patron.fullmatch(str(clave))]:
        del st.session_state[clave]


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
        olvidar_ajustes(nombre)
    for nombre, subido in actuales.items():
        if cargados.get(nombre) != subido.file_id:  # nuevo, o el mismo nombre con otro contenido
            archivos[nombre] = cargar_archivo(subido.name, subido.getvalue())
            cargados[nombre] = subido.file_id
            olvidar_ejecucion(nombre)
            olvidar_ajustes(nombre)


def reiniciar() -> None:
    """Deja la sesión como recién abierta, sin recargar la página.

    Borra los resultados, la recomendación recordada y el estado de cada widget (respuestas,
    inicio y objetivo, algoritmos, ajustes): al volver a dibujarse, cada uno arranca con su
    valor por defecto. Conserva el archivo elegido y los archivos subidos (y su cargador).
    Es el ``on_click`` del botón, que Streamlit corre antes de dibujar de nuevo la pantalla;
    por eso puede borrar el estado de widgets que ya existían.
    """
    for clave in list(st.session_state.keys()):
        if clave not in CLAVES_QUE_SOBREVIVEN_AL_REINICIO:
            del st.session_state[clave]


def barra_lateral() -> str:
    """Barra lateral: sube archivos, elige cuál analizar y reinicia. Devuelve el nombre elegido."""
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
        elegido = st.selectbox("Archivo a analizar", opciones, key="archivo")
        st.button(
            "Reiniciar",
            on_click=reiniciar,
            help="Borra respuestas, selecciones y resultados. Conserva el archivo elegido y "
            "los archivos subidos.",
        )
        return elegido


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


def elegir_direccion(
    archivo: str, problema: ProblemaGrafo
) -> tuple[ProblemaGrafo, tuple]:
    """Pregunta la dirección del grafo solo si el archivo no la declara (manual §5 y §6).

    Muestra lo que se detectó por las aristas y lo deja marcado por omisión. Devuelve el
    problema con la dirección elegida (``con_direccion``: con "No dirigido" se agregan las
    aristas inversas que falten) y la tupla de ajustes que entra en la firma de la ejecución.
    Si el archivo declara ``dirigido`` no pregunta nada y devuelve el problema tal cual.
    """
    if problema.direccion_declarada:
        return problema, ()
    detectado = "Dirigido" if problema.dirigido else "No dirigido"
    motivo = (
        "hay aristas sin su inversa" if problema.dirigido else "todas las aristas tienen su inversa"
    )
    st.markdown(
        f"El archivo no declara si el grafo es dirigido. Por sus aristas se detectó: "
        f"**{detectado}** ({motivo})."
    )
    elegida = st.radio(
        "Dirección de las aristas",
        OPCIONES_DIRECCION,
        index=OPCIONES_DIRECCION.index(detectado),
        horizontal=True,
        key=f"direccion::{archivo}",
        help="No dirigido: cada arista se recorre en los dos sentidos (se agregan las inversas "
        "que falten). Dirigido: solo en el sentido en que está escrita.",
    )
    dirigido = elegida == "Dirigido"
    return problema.con_direccion(dirigido), (dirigido,)


def elegir_movimientos(
    archivo: str, problema: ProblemaLaberinto
) -> tuple[ProblemaLaberinto, tuple]:
    """Movimientos permitidos (4 u 8) y costo por movimiento de un laberinto.

    Arrancan con lo que declara el archivo. El costo de la diagonal es el del archivo si lo
    declara y, si no, el mismo que el del movimiento recto. Devuelve una copia del laberinto
    con lo elegido y la tupla de ajustes de la firma.
    """
    posicion = OPCIONES_MOVIMIENTOS.index(str(problema.movimientos)) if str(
        problema.movimientos
    ) in OPCIONES_MOVIMIENTOS else 0
    columnas = st.columns(2)
    with columnas[0]:
        movimientos = st.radio(
            "Movimientos permitidos",
            OPCIONES_MOVIMIENTOS,
            index=posicion,
            horizontal=True,
            key=f"movimientos::{archivo}",
            help=AYUDA_MOVIMIENTOS,
        )
    with columnas[1]:
        costo = st.number_input(
            "Costo por movimiento",
            min_value=0.0,
            value=float(problema.costo_movimiento),
            step=0.5,
            key=f"costo_movimiento::{archivo}",
            help="Lo que cuesta cada movimiento recto (y la diagonal, si el archivo no declara "
            "otro costo para ella).",
        )
    costo = float(problema.costo_movimiento) if costo is None else float(costo)  # campo vaciado
    elegido = dataclasses.replace(problema, movimientos=int(movimientos), costo_movimiento=costo)
    if elegido.movimientos == 8:
        origen = (
            "el del archivo" if problema.costo_diagonal is not None else "igual que el recto"
        )
        st.caption(
            f"Cada movimiento recto cuesta {costo:g}; cada diagonal cuesta "
            f"{elegido.costo_de_diagonal:g} ({origen}). {AYUDA_MOVIMIENTOS}"
        )
    return elegido, (elegido.movimientos, costo)


def elegir_ajustes(archivo: str, problema: ProblemaDeBusqueda) -> tuple[ProblemaDeBusqueda, tuple]:
    """Las preguntas sobre el propio problema, antes de elegir inicio y objetivo.

    Devuelve el problema ya ajustado y los valores elegidos, que van a la firma de la
    ejecución (cambiar uno deja obsoletos los resultados).
    """
    if isinstance(problema, ProblemaGrafo):
        return elegir_direccion(archivo, problema)
    return elegir_movimientos(archivo, problema)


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


def elegir_algoritmos(
    archivo: str,
    opciones: list[str],
    por_defecto: list[str],
    marcar: list[str] | None = None,
) -> list[str]:
    """Casillas de algoritmos, en el orden del registro.

    Si cambian las opciones o los marcados por defecto (otro objetivo, otra respuesta, la
    casilla de heurística), la lista vuelve a la nueva recomendación; si no cambian, se
    conserva lo que el usuario marcó. Streamlit (1.65) no lo hace solo: con una ``key`` la
    identidad del widget no incluye ``options`` ni ``default``, y la selección vieja se
    quedaría (e incluso se reasignaría por posición a otras opciones). Por eso se recuerda
    la última recomendación y, cuando cambia, se asigna la nueva al estado del widget (la vía
    de Streamlit para cambiar un valor desde el código, que también actualiza lo que ve el
    usuario). Esa asignación y ``default`` no pueden ir juntos: en esa recarga no se pasa.

    ``marcar`` (el botón del experimento propuesto, que se dibuja antes que esta lista) pide
    marcar justo esos algoritmos, aunque la recomendación no haya cambiado: se asigna igual
    que un cambio de recomendación, pero con esos nombres.
    """
    clave = f"algoritmos::{archivo}"
    recomendacion = (tuple(opciones), tuple(por_defecto))
    cambio = st.session_state.get(f"recomendacion::{archivo}") != recomendacion
    if cambio:
        st.session_state[f"recomendacion::{archivo}"] = recomendacion
    reasignar = cambio or marcar is not None
    if reasignar:
        st.session_state[clave] = list(por_defecto if marcar is None else marcar)
    elegidos = st.multiselect(
        "Algoritmos",
        opciones,
        default=None if reasignar else por_defecto,
        key=clave,
        help="Van marcados los recomendados; puedes cambiarlos.",
    )
    return [nombre for nombre in ALGORITMOS if nombre in elegidos]


def avisar_costo_unitario(problema: ProblemaDeBusqueda, algoritmos: list[str]) -> None:
    """Avisa que un grafo sin costos se ejecuta con costo 1 por arista cuando eso importa.

    BFS y DFS no usan los costos; UCS y A* sí. Si el grafo no los trae y se va a ejecutar
    alguno de los dos, el costo de la ruta es su número de pasos y UCS se comporta como BFS.
    """
    if not isinstance(problema, ProblemaGrafo) or problema.ponderado:
        return
    usan = [nombre for nombre in algoritmos if nombre in ("UCS", "A*")]
    if usan:
        nombres = " y ".join(markdown_seguro(nombre) for nombre in usan)
        st.info(
            f"Este grafo no trae costos: con {nombres} cada arista cuesta 1 (costo unitario "
            "asumido), así que el costo de la ruta es su número de pasos."
        )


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


def nombre_de_extremo(extremo: Extremo) -> str | None:
    """El nombre con que se escribe un nodo o una celda en los textos del experimento."""
    if extremo is None:
        return None
    return extremo if isinstance(extremo, str) else f"({extremo[0]}, {extremo[1]})"


def _lista_en_markdown(encabezado: str, lineas: list[str]) -> str:
    """Un encabezado en negritas con una lista de lineas ya escapadas debajo."""
    return "\n".join([f"**{encabezado}:**", "", *(f"- {linea}" for linea in lineas)])


def mostrar_experimento(
    archivo: str, experimento: Experimento, ofrecidos: list[str], con_boton: bool = True
) -> list[str] | None:
    """El experimento que propone el sistema experto, antes de ejecutar nada.

    Pregunta, hipótesis, algoritmo principal y con quién se contrasta, métricas, condiciones
    comunes, otros compatibles, lo descartado (con lo que faltaría en el archivo) y las reglas
    que lo sustentan. Devuelve los algoritmos que pide marcar el botón (los del experimento
    que se pueden ejecutar) si se pulsó, y ``None`` si no. Sin ``con_boton`` (cuando solo hay
    un algoritmo que marcar) no se ofrece el botón.
    """
    seguro = markdown_seguro
    with st.container(border=True):
        st.markdown(f"**{seguro(experimento.titulo)}**")
        st.markdown(f"**Pregunta:** {seguro(experimento.pregunta)}")
        st.markdown(f"**Hipótesis:** {seguro(experimento.hipotesis)}")
        st.markdown(f"**Algoritmo principal:** {seguro(experimento.principal)}")
        if experimento.contrastes:
            st.markdown(
                "**Se contrasta con:** " + ", ".join(seguro(nombre) for nombre in experimento.contrastes)
            )
        st.markdown("**Métricas:** " + ", ".join(seguro(metrica) for metrica in experimento.metricas))
        if experimento.condiciones:
            st.markdown(
                _lista_en_markdown(
                    "Condiciones comunes", [seguro(texto) for texto in experimento.condiciones]
                )
            )
        if experimento.alternativas:
            st.markdown(
                "**Otros compatibles (no entran al experimento):** "
                + ", ".join(seguro(nombre) for nombre in experimento.alternativas)
            )
        if experimento.descartados:
            st.markdown(
                _lista_en_markdown(
                    "Descartados",
                    [
                        f"{seguro(nombre)}: {seguro(razon)}"
                        for nombre, razon in experimento.descartados.items()
                    ],
                )
            )
        if experimento.datos_requeridos:
            st.markdown(
                _lista_en_markdown(
                    "Para poder compararlos habría que añadir al archivo",
                    [seguro(dato) for dato in experimento.datos_requeridos],
                )
            )
        if experimento.reglas:
            st.markdown(
                "**Reglas activadas:** "
                + ", ".join(seguro(regla) for regla in experimento.reglas)
                + " (el detalle está en «Reglas activadas», arriba)."
            )
        del_experimento = [
            nombre for nombre in (experimento.principal, *experimento.contrastes) if nombre in ofrecidos
        ]
        if not con_boton:
            return None
        marcar = st.button(
            "Marcar los algoritmos del experimento",
            key=f"marcar_experimento::{archivo}",
            disabled=not del_experimento,
            help="Deja marcados en la lista de abajo solo el algoritmo principal y sus contrastes.",
        )
    return del_experimento if marcar else None


def panel_del_experimento(
    archivo: str,
    inferencia: ResultadoInferencia | None,
    objetivo: Extremo,
    ofrecidos: list[str],
    con_boton: bool = True,
) -> tuple[Experimento | None, list[str] | None]:
    """Propone y muestra el experimento. Devuelve ``(experimento, algoritmos_a_marcar)``.

    Sin inferencia (el motor falló) no hay panel. Si proponerlo o mostrarlo falla, el error se
    aísla y la pantalla sigue sin experimento.
    """
    if inferencia is None:
        return None, None
    st.subheader("Experimento propuesto")
    with aislar_fallos("proponer el experimento"):
        experimento = proponer_experimento(inferencia, nombre_de_extremo(objetivo))
        if experimento is None:
            st.caption(
                "El sistema experto no propone un experimento para esta combinación: elige "
                "los algoritmos a mano."
            )
            return None, None
        return experimento, mostrar_experimento(archivo, experimento, ofrecidos, con_boton)
    return None, None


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

    Siempre se usa ``ejecutar_comparativa`` (uno por uno): además de la ruta mide el tiempo de
    cada algoritmo, que el resumen de ejecución muestra aunque se corra uno solo, y deja en el
    resultado el inicio, el objetivo y la huella del problema que la comparación revisa.
    """
    resultados: dict[str, ResultadoBusqueda | None] = {}
    for nombre in algoritmos:
        try:
            resultados[nombre] = ejecutar_comparativa(espacio, inicio, objetivo, [nombre])[0]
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


def tiene_ruta(res: ResultadoBusqueda) -> bool:
    """El algoritmo llegó al objetivo y dejó la ruta."""
    return bool(res.encontrada and res.ruta)


def mostrar_ruta(res: ResultadoBusqueda, espacio: EspacioBusqueda) -> None:
    """Evidencia 4: la ruta objetivo, o el aviso expreso de que no existe."""
    if tiene_ruta(res):
        ruta = " → ".join(markdown_seguro(espacio.nombre(estado)) for estado in res.ruta)
        st.success(f"Ruta: {ruta}")
    else:
        # Esta rama tiene su propio aviso: la nota de que no existe ruta si el algoritmo la
        # dejó, o uno genérico (búsqueda interrumpida, entrada inválida).
        st.warning(
            markdown_seguro(NOTA_SIN_RUTA if NOTA_SIN_RUTA in res.notas else AVISO_SIN_RUTA)
        )


def _texto_de_tiempo(tiempo_s: float | None) -> str:
    """El tiempo en milisegundos con las cifras que valen la pena; ``no medido`` sin tiempo."""
    if tiempo_s is None:
        return "no medido"
    milisegundos = tiempo_s * 1000
    if milisegundos >= 100:
        return f"{milisegundos:.0f} ms"
    if milisegundos >= 1:
        return f"{milisegundos:.1f} ms"
    return f"{milisegundos:.3f} ms"


def mostrar_resumen(res: ResultadoBusqueda) -> None:
    """Evidencia 5: costo, longitud del camino, nodos expandidos, iteraciones y tiempo.

    Sin ruta, en lugar de la longitud del camino dice expresamente ``Sin camino``.
    """
    cifras = [f"**Expansiones:** {res.expansiones}", f"**Generados:** {res.generados}"]
    if res.costo is not None:
        cifras.insert(0, f"**Costo:** {res.costo:g}")
    st.markdown(" · ".join(cifras))
    if tiene_ruta(res):
        camino = (
            f"**Longitud del camino:** {_plural(len(res.ruta) - 1, 'paso', 'pasos')} "
            f"({_plural(len(res.ruta), 'nodo', 'nodos')})"
        )
    else:
        camino = "**Sin camino**: no hay ruta del inicio al objetivo"
    st.markdown(
        f"{camino} · **Iteraciones:** {res.expansiones} · "
        f"**Tiempo:** {_texto_de_tiempo(res.tiempo_s)}"
    )


def mostrar_terminacion(res: ResultadoBusqueda) -> None:
    """Evidencia 6: por qué terminó la búsqueda, y las notas del algoritmo."""
    st.markdown(markdown_seguro(condicion_de_terminacion(res)))
    # La nota de que no existe ruta ya es el aviso de la evidencia 4.
    notas = [nota for nota in res.notas if tiene_ruta(res) or nota != NOTA_SIN_RUTA]
    mostrar_notas(notas)


def mostrar_orden(res: ResultadoBusqueda, espacio: EspacioBusqueda) -> None:
    """Evidencia 3: orden en que se expandieron los estados (acortado si son muchos)."""
    st.caption(LEYENDA_DEL_ORDEN)
    if not res.orden_expansion:
        return
    visibles = res.orden_expansion[:MAX_NODOS_EN_ORDEN]
    orden = " → ".join(markdown_seguro(espacio.nombre(estado)) for estado in visibles)
    resto = len(res.orden_expansion) - len(visibles)
    if resto > 0:
        orden += f" … y {resto} más"
    st.markdown(f"**Orden de expansión:** {orden}")


def mostrar_tabla(res: ResultadoBusqueda, espacio: EspacioBusqueda) -> None:
    """Evidencia 2: tabla de iteraciones, recortada a ``MAX_FILAS_TABLA`` filas con aviso."""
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


AYUDA_PASO_A_PASO = (
    "Muestra la búsqueda después de cada iteración: el nodo actual en morado, la frontera "
    "en amarillo y lo ya explorado en verde. Apagado, se ve el resultado completo con la ruta."
)


def elegir_paso(archivo: str, nombre: str, res: ResultadoBusqueda) -> int | None:
    """Reproductor paso a paso bajo la gráfica: ``None`` (resultado completo) o la iteración elegida.

    Solo se ofrece si la búsqueda tuvo al menos dos iteraciones (un slider necesita un rango).
    """
    if len(res.pasos) < 2:
        return None
    if not st.toggle(
        "Ver paso a paso", key=f"ver_paso::{archivo}::{nombre}", help=AYUDA_PASO_A_PASO
    ):
        return None
    return st.slider("Iteración", 0, len(res.pasos) - 1, 0, key=f"paso::{archivo}::{nombre}")


@st.fragment
def mostrar_grafica(
    archivo: str,
    nombre: str,
    res: ResultadoBusqueda,
    problema: ProblemaDeBusqueda,
    inicio: Extremo,
    objetivo: Extremo,
) -> None:
    """Evidencia 1: dibujo del grafo o del laberinto con la ruta y el orden de expansión.

    Es un fragmento: mover el slider vuelve a dibujar solo esta gráfica, no toda la pantalla.
    Por eso aísla sus propios fallos (la ejecución del fragmento no pasa por quien lo llamó).
    """
    with aislar_fallos(f"dibujar la gráfica de {markdown_seguro(nombre)}"):
        paso = elegir_paso(archivo, nombre, res)
        if isinstance(problema, ProblemaGrafo):
            figura = dibujar_grafo(problema, res, inicio, objetivo, paso=paso)
        else:
            figura = dibujar_laberinto(problema, res, inicio, objetivo, paso=paso)
        st.pyplot(figura)


def mostrar_algoritmo(
    archivo: str,
    nombre: str,
    res: ResultadoBusqueda | None,
    problema: ProblemaDeBusqueda,
    espacio: EspacioBusqueda,
    inicio: Extremo,
    objetivo: Extremo,
) -> None:
    """Contenido de la pestaña de un algoritmo: las seis evidencias del manual, numeradas.

    Cada bloque falla por separado y, aunque falle, los demás se muestran con su encabezado.
    """
    seguro = markdown_seguro(nombre)
    if res is None:
        st.error(f"No se pudo ejecutar {seguro} con este archivo.")
        return
    bloques = (
        (
            f"dibujar la gráfica de {seguro}",
            lambda: mostrar_grafica(archivo, nombre, res, problema, inicio, objetivo),
        ),
        (f"mostrar la tabla de iteraciones de {seguro}", lambda: mostrar_tabla(res, espacio)),
        (f"mostrar el orden de búsqueda de {seguro}", lambda: mostrar_orden(res, espacio)),
        (f"mostrar la ruta de {seguro}", lambda: mostrar_ruta(res, espacio)),
        (f"mostrar el resumen de ejecución de {seguro}", lambda: mostrar_resumen(res)),
        (
            f"mostrar la condición de terminación de {seguro}",
            lambda: mostrar_terminacion(res),
        ),
    )
    for numero, (evidencia, (descripcion, mostrar)) in enumerate(zip(EVIDENCIAS, bloques), start=1):
        st.markdown(f"##### {numero}. {evidencia}")
        with aislar_fallos(descripcion):
            mostrar()


def elegir_criterio(archivo: str, meta: str | None) -> str:
    """Criterio de la conclusión; arranca con el que corresponde a lo que se quiso resolver."""
    por_defecto = CRITERIO_POR_META.get(meta, CRITERIO_POR_DEFECTO)
    return st.selectbox(
        "Criterio de comparación",
        CRITERIOS,
        index=CRITERIOS.index(por_defecto),
        format_func=lambda codigo: ETIQUETAS_CRITERIO.get(codigo, codigo),
        key=f"criterio::{archivo}",
        help="Cambiarlo cambia la conclusión, no vuelve a ejecutar nada.",
    )


def texto_de_condiciones(condiciones: list[Condicion]) -> str:
    """El registro de condiciones como lista de markdown (``- **Costos:** ...``)."""
    lineas = [f"- **{markdown_seguro(c.nombre)}:** {markdown_seguro(c.valor)}" for c in condiciones]
    return "\n".join(["**Condiciones de la comparación**", "", *lineas])


def mostrar_conclusion(
    resultados: list[ResultadoBusqueda],
    criterio: str,
    experimento: Experimento | None,
    condiciones: list[Condicion],
    inferencia: ResultadoInferencia | None,
) -> None:
    """La conclusión automática en sus cinco partes, una por bloque de markdown.

    Si los resultados no son comparables (otro inicio, otro objetivo, otro problema), antes
    de la conclusión se dice por qué.
    """
    ok, motivos = comparables(resultados, criterio)
    if not ok:
        st.warning(
            markdown_seguro("No se pueden comparar estos resultados: " + " ".join(motivos))
        )
    conclusion = conclusion_automatica(
        resultados,
        criterio,
        experimento=experimento,
        condiciones=condiciones,
        hechos=inferencia.hechos if inferencia is not None else None,
    )
    mostrar_partes_de_la_conclusion(conclusion)


def mostrar_partes_de_la_conclusion(conclusion: ConclusionAutomatica) -> None:
    """Las cinco partes de una conclusión, una por bloque de markdown (manual §9.6)."""
    for parte, texto in (
        ("Criterio", conclusion.criterio),
        ("Resultados", conclusion.resultados),
        ("Favorecido", conclusion.favorecido),
        ("Justificación", conclusion.justificacion),
        ("Limitaciones", conclusion.limitaciones),
    ):
        st.markdown(f"**{parte}:** {markdown_seguro(texto)}")


def mostrar_comparativa(
    archivo: str,
    resultados: list[ResultadoBusqueda],
    problema: ProblemaDeBusqueda,
    inicio: Extremo,
    objetivo: Extremo,
    inferencia: ResultadoInferencia | None,
    experimento: Experimento | None,
    meta: str | None,
) -> None:
    """La pestaña "Comparación": tabla, gráficas de desempeño, condiciones y conclusión.

    Cada bloque se aísla: si falla la tabla, las gráficas (que salen de ella) se omiten y lo
    demás se muestra igual.
    """
    tabla = None
    with aislar_fallos("mostrar la tabla comparativa"):
        tabla = tabla_comparativa(resultados)
        st.dataframe(tabla, hide_index=True)
    if tabla is not None:
        with aislar_fallos("dibujar las gráficas de desempeño"):
            st.pyplot(dibujar_desempeno(tabla))
    condiciones: list[Condicion] = []
    with aislar_fallos("registrar las condiciones de la comparación"):
        condiciones = registro_de_condiciones(problema, inicio, objetivo)
        st.markdown(texto_de_condiciones(condiciones))
    criterio = elegir_criterio(archivo, meta)
    with aislar_fallos("redactar la conclusión de la comparación"):
        mostrar_conclusion(resultados, criterio, experimento, condiciones, inferencia)
    with aislar_fallos("explicar la comparativa"):
        texto = explicar(resultados, inferencia)
        with st.expander(ETIQUETA_DE_LA_EXPLICACION):
            for parrafo in texto.split("\n\n"):
                st.markdown(markdown_seguro(parrafo))


def mostrar_ultima_ejecucion(
    archivo: str,
    firma: tuple,
    problema: ProblemaDeBusqueda,
    espacio: EspacioBusqueda,
    inicio: Extremo,
    objetivo: Extremo,
    experimento: Experimento | None = None,
    meta: str | None = None,
) -> None:
    """Muestra la última ejecución solo si es de este archivo y de esta selección."""
    ultima = st.session_state.get("ultima_ejecucion")
    if not ultima or ultima["archivo"] != archivo or ultima["firma"] != firma:
        return
    resultados = ultima["resultados"]
    # La comparación solo usa lo que salió bien, y necesita al menos dos resultados.
    validos = [res for res in resultados.values() if res is not None]
    con_comparativa = len(validos) >= 2
    st.subheader("Resultados")
    pestanas = st.tabs([*resultados, PESTANA_COMPARATIVA] if con_comparativa else list(resultados))
    for pestana, (nombre, res) in zip(pestanas, resultados.items()):
        with pestana:
            mostrar_algoritmo(archivo, nombre, res, problema, espacio, inicio, objetivo)
    if con_comparativa:
        with pestanas[-1]:
            mostrar_comparativa(
                archivo, validos, problema, inicio, objetivo,
                ultima.get("inferencia"), experimento, meta,
            )


# ---------------------------------------------------------------------------
# Optimización: el algoritmo genético
# ---------------------------------------------------------------------------

def texto_de_hechos_de_optimizacion(problema: ProblemaOptimizacion | ProblemaPaisaje) -> str:
    """``función de 2 variables y 1 restricción; el archivo pide maximizar``: lo que se detectó."""
    meta = "maximizar" if problema.objetivo == "max" else "minimizar"
    if isinstance(problema, ProblemaPaisaje):
        forma = f"paisaje discreto de {_plural(problema.n, 'estado', 'estados')}"
    else:
        forma = f"función de {_plural(len(problema.variables), 'variable', 'variables')}"
        if problema.restricciones:
            forma += f" y {_plural(len(problema.restricciones), 'restricción', 'restricciones')}"
    return f"{forma}; el archivo pide {meta}"


def elegir_modo(
    archivo: str, problema: ProblemaOptimizacion | ProblemaPaisaje
) -> ProblemaOptimizacion | ProblemaPaisaje:
    """Pregunta ¿Maximizar o minimizar? (arranca con lo que dice el archivo) y aplica la respuesta."""
    modo = st.radio(
        "¿Maximizar o minimizar?",
        OPCIONES_MODO,
        index=0 if problema.objetivo == "max" else 1,
        horizontal=True,
        key=f"modo::{archivo}",
        help="Maximizar busca el mayor valor de la función; minimizar, el menor.",
    )
    return dataclasses.replace(problema, objetivo="max" if modo == OPCIONES_MODO[0] else "min")


def consultar_experto_de_optimizacion(
    archivo: str, problema: ProblemaOptimizacion | ProblemaPaisaje
) -> tuple[ResultadoInferencia | None, ProblemaOptimizacion | ProblemaPaisaje]:
    """Información detectada, la pregunta de maximizar o minimizar y la recomendación.

    En optimización el sistema experto conoce dos algoritmos (Hill Climbing y genético) y no
    hay rutas: la prioridad (rapidez o garantía) no cambia nada y no se pregunta. Si el análisis
    o el motor fallan se avisa y la pantalla sigue, porque los dos se pueden ejecutar igual.
    Devuelve ``(inferencia, problema con el modo elegido)``.
    """
    hechos = None
    with aislar_fallos("analizar el archivo para el sistema experto"):
        hechos = analizar(problema, None)
    st.subheader("Información detectada")
    st.markdown(texto_de_hechos_de_optimizacion(problema))
    st.subheader("Preguntas")
    problema = elegir_modo(archivo, problema)
    inferencia = None
    if hechos is not None:
        with aislar_fallos("consultar el sistema experto"):
            inferencia = inferir(hechos, META_OPTIMIZAR, PRIORIDAD_POR_DEFECTO)
    if inferencia is None:
        st.caption("Se ejecutan Hill Climbing y el algoritmo genético, los que resuelven este tipo de archivo.")
    else:
        mostrar_recomendacion(inferencia)
    return inferencia, problema


def elegir_parametros(
    archivo: str, problema: ProblemaOptimizacion | ProblemaPaisaje
) -> ParametrosGA | None:
    """Los seis parámetros del genético, con los valores del archivo (o los base) de partida.

    No se acotan en el campo: cualquier valor se escribe y ``revisar_configuracion`` dice qué
    está mal. Devuelve ``None`` si alguno quedó vacío.
    """
    base = problema.parametros
    st.subheader("Parámetros del algoritmo genético")
    primera, segunda = st.columns(3), st.columns(3)
    with primera[0]:
        poblacion = st.number_input(
            "Población", value=int(base.poblacion), step=1, key=f"ga_poblacion::{archivo}",
            help="Individuos en cada generación.",
        )
    with primera[1]:
        generaciones = st.number_input(
            "Generaciones", value=int(base.generaciones), step=1, key=f"ga_generaciones::{archivo}",
            help="Cuántas generaciones se calculan después de la inicial.",
        )
    with primera[2]:
        elitismo = st.number_input(
            "Elitismo", value=int(base.elitismo), step=1, key=f"ga_elitismo::{archivo}",
            help="Los mejores individuos que pasan sin cambios a la siguiente generación.",
        )
    with segunda[0]:
        prob_cruce = st.number_input(
            "Probabilidad de cruce", value=float(base.prob_cruce), step=0.05, format="%g",
            key=f"ga_prob_cruce::{archivo}", help="Entre 0 y 1.",
        )
    with segunda[1]:
        prob_mutacion = st.number_input(
            "Probabilidad de mutación", value=float(base.prob_mutacion), step=0.05, format="%g",
            key=f"ga_prob_mutacion::{archivo}", help="Entre 0 y 1: por cada gen.",
        )
    with segunda[2]:
        semilla = st.number_input(
            "Semilla", value=int(base.semilla), step=1, key=f"ga_semilla::{archivo}",
            help="Con la misma semilla y los mismos parámetros, el resultado es el mismo.",
        )
    valores = (poblacion, generaciones, elitismo, prob_cruce, prob_mutacion, semilla)
    if any(valor is None for valor in valores):
        return None
    return ParametrosGA(
        poblacion=int(poblacion), generaciones=int(generaciones), elitismo=int(elitismo),
        prob_cruce=float(prob_cruce), prob_mutacion=float(prob_mutacion), semilla=int(semilla),
    )


def elegir_parametros_hc(
    archivo: str, problema: ProblemaOptimizacion | ProblemaPaisaje
) -> ParametrosHC | None:
    """Los parámetros del Hill Climbing (laterales, reinicios, iteraciones y paso).

    No se acotan en el campo: ``revisar_configuracion`` dice qué está mal. Devuelve ``None`` si
    alguno quedó vacío. La semilla es la del genético (así los dos se comparan bajo las mismas
    condiciones).
    """
    base = ParametrosHC()
    st.subheader("Parámetros del Hill Climbing")
    columnas = st.columns(4)
    with columnas[0]:
        laterales = st.number_input(
            "Movimientos laterales", value=int(base.max_laterales), step=1,
            key=f"hc_max_laterales::{archivo}",
            help="Cuántos movimientos seguidos a un vecino con el mismo valor se permiten en una "
            "meseta antes de rendirse.",
        )
    with columnas[1]:
        reinicios = st.number_input(
            "Reinicios", value=int(base.reinicios), step=1, key=f"hc_reinicios::{archivo}",
            help="Cuántas veces se vuelve a empezar desde un estado al azar cuando la búsqueda "
            "se queda en un óptimo local.",
        )
    with columnas[2]:
        iteraciones = st.number_input(
            "Iteraciones máximas", value=int(base.max_iteraciones), step=1,
            key=f"hc_max_iteraciones::{archivo}", help="Tope de pasos en total, entre todos los intentos.",
        )
    with columnas[3]:
        paso = st.number_input(
            "Paso (variables reales)", value=float(base.paso_relativo), step=0.005, format="%g",
            key=f"hc_paso_relativo::{archivo}",
            help="Tamaño del paso de una variable real como fracción de su rango (entre 0 y 1). "
            "Las variables enteras y el paisaje avanzan de uno en uno.",
        )
    valores = (laterales, reinicios, iteraciones, paso)
    if any(valor is None for valor in valores):
        return None
    return ParametrosHC(
        max_laterales=int(laterales), reinicios=int(reinicios),
        max_iteraciones=int(iteraciones), paso_relativo=float(paso),
    )


def elegir_corridas(archivo: str) -> int:
    """Cuántas corridas se comparan (experimento E5): de ``MIN_CORRIDAS`` a ``MAX_CORRIDAS``."""
    corridas = st.number_input(
        "Corridas para comparar",
        min_value=MIN_CORRIDAS,
        max_value=MAX_CORRIDAS,
        value=CORRIDAS_POR_DEFECTO,
        step=1,
        key=f"ga_corridas::{archivo}",
        help="Cuántas veces se corre el algoritmo con semillas consecutivas (desde la de arriba) "
        "para ver cuánto cambia el resultado. La primera corrida es la que se muestra completa.",
    )
    return int(corridas) if corridas is not None else CORRIDAS_POR_DEFECTO


def revisar_configuracion(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    parametros: ParametrosGA | None,
    parametros_hc: ParametrosHC | None,
    corridas: int,
) -> str | None:
    """Por qué no se puede ejecutar todavía (parámetros inválidos o demasiado trabajo), o ``None``."""
    if parametros_hc is None:
        return "Escribe un valor en cada parámetro del Hill Climbing."
    error = validar_parametros_hc(parametros_hc)
    if error is not None:
        return error
    if parametros is None:
        return "Escribe un valor en cada parámetro del algoritmo genético."
    error = validar_parametros(parametros)
    if error is not None:
        return error
    por_genetico = (1 + corridas) * evaluaciones_esperadas(parametros)
    por_hc = (1 + corridas) * evaluaciones_esperadas_hc(problema, parametros_hc)
    total = por_genetico + por_hc
    if total > MAX_EVALUACIONES:
        return (
            f"Con estos valores los dos algoritmos harían hasta {total:,} evaluaciones de la "
            f"función (la corrida y las {corridas} corridas de la comparación); el máximo es "
            f"{MAX_EVALUACIONES:,}. Baja la población, las generaciones, las iteraciones, los "
            "reinicios o las corridas."
        )
    return None


def ejecutar_optimizacion(
    problema: ProblemaOptimizacion | ProblemaPaisaje, parametros_hc: ParametrosHC, corridas: int
) -> dict:
    """Una corrida de cada algoritmo (con la semilla del ajuste) y la comparación de ``corridas``.

    Cada parte falla por separado y queda en ``None``: las otras se muestran igual.
    """
    corrida_hc = corrida = comparacion = None
    try:
        corrida_hc = ejecutar_hill_climbing(problema, parametros_hc)
    except Exception:
        LOG.exception("Falló el Hill Climbing")
    try:
        corrida = ejecutar_genetico(problema)
    except Exception:
        LOG.exception("Falló el algoritmo genético")
    try:
        comparacion = comparar_hc_y_genetico(problema, parametros_hc, corridas)
    except Exception:
        LOG.exception("Falló la comparación de corridas")
    return {
        "corrida_hc": corrida_hc,
        "corrida": corrida,
        "comparacion": comparacion,
        "parametros_hc": parametros_hc,
    }


def _texto_de_valor(valor: float) -> str:
    return "sin valor" if math.isnan(valor) else formatear_numero(valor)


def mostrar_graficas_del_genetico(
    problema: ProblemaOptimizacion | ProblemaPaisaje, res: ResultadoGenetico
) -> None:
    """Evidencia 1: la función con la población final y el mejor, y la convergencia."""
    with aislar_fallos("dibujar la gráfica de la función"):
        figura = dibujar_funcion(problema, res)
        if figura is None:
            st.caption(
                "La gráfica de la función solo se dibuja con una o dos variables; "
                "la de convergencia sí se muestra."
            )
        else:
            st.pyplot(figura)
    with aislar_fallos("dibujar la gráfica de convergencia"):
        st.pyplot(dibujar_convergencia(res))


def mostrar_tabla_recortada(tabla, unidad: str) -> None:
    """Una tabla de a lo más ``MAX_FILAS_TABLA`` filas, con aviso si se recortó."""
    st.dataframe(tabla.head(MAX_FILAS_TABLA), hide_index=True)
    if len(tabla) > MAX_FILAS_TABLA:
        st.info(
            f"La tabla muestra solo las primeras {MAX_FILAS_TABLA} de {len(tabla)} {unidad}; "
            "el algoritmo se ejecutó completo."
        )


def mostrar_mejor_solucion_del_genetico(res: ResultadoGenetico) -> None:
    """Evidencia 4: el mejor individuo con su valor, o el aviso de que nada se pudo evaluar."""
    if not math.isfinite(res.mejor_fitness):
        st.warning("Ningún individuo se pudo evaluar: la función falla en todo el dominio.")
        return
    individuo = markdown_seguro(texto_de_individuo(res.mejor_individuo))
    st.success(f"Mejor solución: {individuo} (valor {formatear_numero(res.mejor_fitness)})")
    if not res.factible:
        st.warning("La mejor solución encontrada no cumple todas las restricciones.")


def mostrar_resumen_del_genetico(res: ResultadoGenetico) -> None:
    """Evidencia 5: mejor valor, generaciones, evaluaciones, tiempo, semilla y convergencia."""
    generaciones = res.generaciones[-1].generacion
    st.markdown(
        f"**Mejor valor:** {_texto_de_valor(res.mejor_fitness)} · "
        f"**Generaciones:** {generaciones} · **Evaluaciones:** {res.evaluaciones}"
    )
    cifras = [f"**Tiempo:** {_texto_de_tiempo(res.tiempo_s)}", f"**Semilla:** {res.semilla}"]
    if math.isfinite(res.mejor_fitness):
        cifras.append(f"**Convergió en la generación:** {generacion_de_convergencia(res)}")
    st.markdown(" · ".join(cifras))


def mostrar_graficas_de_hc(
    problema: ProblemaOptimizacion | ProblemaPaisaje, res: ResultadoHC
) -> None:
    """Evidencia 1: la función con la trayectoria y el mejor, y la convergencia."""
    with aislar_fallos("dibujar la trayectoria del Hill Climbing"):
        figura = dibujar_trayectoria_hc(problema, res)
        if figura is None:
            st.caption(
                "La trayectoria solo se dibuja con una o dos variables; la de convergencia sí "
                "se muestra."
            )
        else:
            st.pyplot(figura)
    with aislar_fallos("dibujar la gráfica de convergencia del Hill Climbing"):
        st.pyplot(dibujar_convergencia_hc(res))


def mostrar_mejor_solucion_de_hc(res: ResultadoHC) -> None:
    """Evidencia 4: el mejor estado con su valor, o el aviso de que nada se pudo evaluar."""
    if not math.isfinite(res.mejor_valor):
        st.warning("Ningún estado se pudo evaluar: la función falla en todo el dominio.")
        return
    estado = markdown_seguro(texto_de_individuo(res.mejor_estado))
    st.success(f"Mejor solución: {estado} (valor {formatear_numero(res.mejor_valor)})")
    if not res.factible:
        st.warning("La mejor solución encontrada no cumple todas las restricciones.")


def mostrar_resumen_de_hc(res: ResultadoHC) -> None:
    """Evidencia 5: mejor valor, iteraciones, reinicios, laterales, evaluaciones y tiempo."""
    st.markdown(
        f"**Mejor valor:** {_texto_de_valor(res.mejor_valor)} · "
        f"**Iteraciones:** {res.iteraciones} · **Reinicios:** {res.reinicios_hechos} · "
        f"**Movimientos laterales:** {res.laterales_hechos} · **Evaluaciones:** {res.evaluaciones}"
    )
    cifras = [f"**Tiempo:** {_texto_de_tiempo(res.tiempo_s)}", f"**Semilla:** {res.semilla}"]
    if math.isfinite(res.mejor_valor):
        cifras.append(f"**Dejó de mejorar en el paso:** {paso_de_convergencia(res)}")
    st.markdown(" · ".join(cifras))


def mostrar_hill_climbing(
    problema: ProblemaOptimizacion | ProblemaPaisaje, res: ResultadoHC | None
) -> None:
    """Contenido de la pestaña del Hill Climbing: las seis evidencias del manual, numeradas."""
    if res is None:
        st.error("No se pudo ejecutar el Hill Climbing con este archivo.")
        return
    bloques = (
        ("dibujar las gráficas del Hill Climbing", lambda: mostrar_graficas_de_hc(problema, res)),
        (
            "mostrar la tabla de iteraciones del Hill Climbing",
            lambda: mostrar_tabla_recortada(tabla_hill_climbing(res), "filas (el estado inicial y los pasos)"),
        ),
        (
            "mostrar la secuencia de mejores soluciones",
            lambda: (
                st.caption("Solo los pasos en los que mejoró el mejor valor."),
                mostrar_tabla_recortada(cambios_del_mejor_hc(res), "filas"),
            ),
        ),
        ("mostrar la mejor solución", lambda: mostrar_mejor_solucion_de_hc(res)),
        ("mostrar el resumen de ejecución del Hill Climbing", lambda: mostrar_resumen_de_hc(res)),
        (
            "mostrar la condición de terminación del Hill Climbing",
            lambda: st.markdown(markdown_seguro(condicion_de_terminacion_hc(res))),
        ),
    )
    for numero, (evidencia, (descripcion, mostrar)) in enumerate(zip(EVIDENCIAS_HC, bloques), start=1):
        st.markdown(f"##### {numero}. {evidencia}")
        with aislar_fallos(descripcion):
            mostrar()


def mostrar_genetico(
    problema: ProblemaOptimizacion | ProblemaPaisaje, res: ResultadoGenetico | None
) -> None:
    """Contenido de la pestaña del genético: las seis evidencias del manual, numeradas."""
    if res is None:
        st.error("No se pudo ejecutar el algoritmo genético con este archivo.")
        return
    bloques = (
        ("dibujar las gráficas del algoritmo genético", lambda: mostrar_graficas_del_genetico(problema, res)),
        (
            "mostrar la tabla de iteraciones del algoritmo genético",
            lambda: mostrar_tabla_recortada(tabla_genetico(res), "filas (la generación 0 y las siguientes)"),
        ),
        (
            "mostrar la secuencia de mejores soluciones",
            lambda: (
                st.caption("Solo las generaciones en las que cambió el mejor individuo."),
                mostrar_tabla_recortada(cambios_del_mejor(res), "filas"),
            ),
        ),
        ("mostrar la mejor solución", lambda: mostrar_mejor_solucion_del_genetico(res)),
        ("mostrar el resumen de ejecución del algoritmo genético", lambda: mostrar_resumen_del_genetico(res)),
        (
            "mostrar la condición de terminación del algoritmo genético",
            lambda: st.markdown(markdown_seguro(condicion_de_terminacion_genetico(res))),
        ),
    )
    for numero, (evidencia, (descripcion, mostrar)) in enumerate(
        zip(EVIDENCIAS_GENETICO, bloques), start=1
    ):
        st.markdown(f"##### {numero}. {evidencia}")
        with aislar_fallos(descripcion):
            mostrar()


def texto_del_resumen_de_corridas(resumen: dict[str, float]) -> str:
    """``**Mejor valor:** 10 · **Peor valor:** ...``: el resumen de ``comparar_corridas``."""
    return (
        f"**Mejor valor:** {_texto_de_valor(resumen['mejor'])} · "
        f"**Peor valor:** {_texto_de_valor(resumen['peor'])} · "
        f"**Media:** {_texto_de_valor(resumen['media'])} · "
        f"**Desviación estándar:** {_texto_de_valor(resumen['desviacion'])}"
    )


def mostrar_comparativa_de_optimizacion(
    problema: ProblemaOptimizacion | ProblemaPaisaje,
    comparacion: ComparacionOptimizacion | None,
    parametros_hc: ParametrosHC,
) -> None:
    """Pestaña de la comparación: resumen por algoritmo, corridas de cada uno, gráfica,
    condiciones y la conclusión de cinco partes."""
    if comparacion is None:
        st.error("No se pudieron comparar las corridas de los algoritmos.")
        return
    with aislar_fallos("mostrar el resumen por algoritmo"):
        st.dataframe(tabla_de_resumen(comparacion, problema.objetivo), hide_index=True)
    with aislar_fallos("mostrar la tabla de las corridas del Hill Climbing"):
        st.markdown("**Corridas del Hill Climbing**")
        st.dataframe(comparacion.tabla_hc, hide_index=True)
    with aislar_fallos("mostrar la tabla de las corridas del genético"):
        st.markdown("**Corridas del genético**")
        st.dataframe(comparacion.tabla_ga, hide_index=True)
    with aislar_fallos("dibujar la gráfica de las corridas"):
        st.pyplot(dibujar_comparacion_algoritmos(comparacion.tabla_hc, comparacion.tabla_ga))
    with aislar_fallos("registrar las condiciones de la comparación"):
        semillas = tuple(int(semilla) for semilla in comparacion.tabla_hc["Semilla"])
        condiciones = registro_de_condiciones(problema, None, None, semillas=semillas)
        st.markdown(texto_de_condiciones([*condiciones, *condiciones_de_hill_climbing(parametros_hc)]))
    with aislar_fallos("redactar la conclusión de la comparación"):
        mostrar_partes_de_la_conclusion(conclusion_hc_vs_genetico(problema, comparacion, parametros_hc))


def mostrar_ultima_optimizacion(
    archivo: str, firma: tuple, problema: ProblemaOptimizacion | ProblemaPaisaje, corridas: int
) -> None:
    """Muestra la última ejecución solo si es de este archivo y de esta selección."""
    ultima = st.session_state.get("ultima_ejecucion")
    if not ultima or ultima["archivo"] != archivo or ultima["firma"] != firma:
        return
    datos = ultima.get("optimizacion")
    if datos is None:
        return
    st.subheader("Resultados")
    hill, genetico, comparativa = st.tabs(
        [PESTANA_HC, PESTANA_GENETICO, f"Comparativa ({corridas} corridas)"]
    )
    with hill:
        mostrar_hill_climbing(problema, datos["corrida_hc"])
    with genetico:
        mostrar_genetico(problema, datos["corrida"])
    with comparativa:
        mostrar_comparativa_de_optimizacion(problema, datos["comparacion"], datos["parametros_hc"])


def pantalla_de_optimizacion(
    archivo: str, problema: ProblemaOptimizacion | ProblemaPaisaje
) -> None:
    """Preguntar, recomendar, ajustar los parámetros, ejecutar los dos algoritmos y ver los resultados."""
    inferencia, problema = consultar_experto_de_optimizacion(archivo, problema)
    experimento, _ = panel_del_experimento(
        archivo, inferencia, None, [PESTANA_HC, PESTANA_GENETICO], con_boton=False
    )
    if experimento is not None:
        st.caption("El experimento se ejecuta con las corridas que se eligen abajo.")
    parametros_hc = elegir_parametros_hc(archivo, problema)
    parametros = elegir_parametros(archivo, problema)
    corridas = elegir_corridas(archivo)
    error = revisar_configuracion(problema, parametros, parametros_hc, corridas)
    if error is not None:
        st.error(markdown_seguro(error))
    else:
        problema = dataclasses.replace(problema, parametros=parametros)

    # Cambiar el modo, un parámetro o las corridas deja obsoletos los resultados.
    firma = (
        problema.objetivo,
        dataclasses.astuple(parametros) if parametros is not None else None,
        dataclasses.astuple(parametros_hc) if parametros_hc is not None else None,
        corridas,
    )
    bloqueado = error is not None
    if st.button("Ejecutar", type="primary", disabled=bloqueado) and not bloqueado:
        st.session_state["ultima_ejecucion"] = {
            "archivo": archivo,
            "firma": firma,
            "optimizacion": ejecutar_optimizacion(problema, parametros_hc, corridas),
            "inferencia": inferencia,
        }
    mostrar_ultima_optimizacion(archivo, firma, problema, corridas)


# ---------------------------------------------------------------------------
# Pantalla
# ---------------------------------------------------------------------------

def pantalla_de_busqueda(archivo: str, problema: ProblemaDeBusqueda) -> None:
    """Ajustar el problema, elegir inicio, objetivo y algoritmos; ejecutar; ver los resultados."""
    problema, ajustes = elegir_ajustes(archivo, problema)
    espacio = crear_espacio(problema)
    inicio, objetivo = elegir_extremos(archivo, problema)
    if isinstance(problema, ProblemaLaberinto):
        mostrar_vista_previa(problema, inicio, objetivo)
    inferencia, respuestas = consultar_experto(archivo, problema, objetivo)
    opciones = opciones_de_algoritmos(espacio, objetivo, tiene_costos_negativos(problema))
    opciones, por_defecto = algoritmos_ofrecidos(opciones, inferencia)
    experimento, marcar = panel_del_experimento(archivo, inferencia, objetivo, opciones)
    algoritmos = elegir_algoritmos(archivo, opciones, por_defecto, marcar)
    avisar_costo_unitario(problema, algoritmos)

    incidencias = validar_seleccion(problema, inicio, objetivo)
    mostrar_incidencias(incidencias)
    if not algoritmos:
        st.warning("Elige al menos un algoritmo para poder ejecutar.")
    bloqueado = not algoritmos or any(i.severidad == "error" for i in incidencias)

    # Cambiar una respuesta, la casilla de heurística o un ajuste del problema (la dirección,
    # los movimientos, su costo) también deja obsoletos los resultados.
    firma = (inicio, objetivo, tuple(algoritmos), *respuestas, *ajustes)
    if st.button("Ejecutar", type="primary", disabled=bloqueado) and not bloqueado:
        st.session_state["ultima_ejecucion"] = {
            "archivo": archivo,
            "firma": firma,
            "resultados": ejecutar_algoritmos(espacio, inicio, objetivo, algoritmos),
            "inferencia": inferencia,
        }
    mostrar_ultima_ejecucion(
        archivo, firma, problema, espacio, inicio, objetivo, experimento, respuestas[0]
    )


def pantalla() -> None:
    """Pantalla completa: barra lateral, resumen del archivo, incidencias y búsqueda."""
    st.title("Algoritmos de búsqueda y optimización")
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
        pantalla_de_optimizacion(archivo, carga.problema)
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
