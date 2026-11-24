"""Dibujo de laberintos, con la ruta y el orden de expansión de una búsqueda.

El laberinto es una sola imagen (``ax.imshow``) de códigos de color, así que dibujarlo
cuesta lo mismo con 100 celdas que con 10 000. Los números de orden son un texto por
celda expandida y por eso solo se ponen en laberintos de hasta 400 celdas.

Nada aquí lanza una excepción por un dato raro (una celda fuera de la matriz, una
matriz con filas de distinto largo, un resultado de un grafo): se ignora lo que no encaja.
"""
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from integradora.busqueda.resultado import ResultadoBusqueda
from integradora.datos.modelos import ProblemaLaberinto
from integradora.visual.estilo import (
    COLOR_ACTUAL,
    COLOR_CUADRICULA,
    COLOR_EXPLORADO,
    COLOR_FRONTERA,
    COLOR_INICIO,
    COLOR_LIBRE,
    COLOR_OBJETIVO,
    COLOR_PARED,
    COLOR_RUTA,
    COLOR_VISITADO,
    MAX_CELDAS_NUMEROS,
    agregar_leyenda,
    nueva_figura,
    texto_seguro,
    titular,
)
from integradora.visual.pasos import Situacion, aviso_del_paso, situacion_del_paso

Celda = tuple[int, int]

# Código de cada celda en la imagen; la posición en ``_COLORES`` es el código.
_LIBRE, _PARED, _VISITADA, _RUTA, _INICIO, _OBJETIVO, _ACTUAL, _FRONTERA, _EXPLORADA = range(9)
_COLORES = [
    COLOR_LIBRE, COLOR_PARED, COLOR_VISITADO, COLOR_RUTA, COLOR_INICIO, COLOR_OBJETIVO,
    COLOR_ACTUAL, COLOR_FRONTERA, COLOR_EXPLORADO,
]

# Tamaño en pulgadas de una celda, y límites de la figura.
_LADO_CELDA = 0.55
_ANCHO = (4.0, 12.0)
_ALTO = (3.0, 9.5)


def _codigos_de_la_matriz(matriz: list[list[int]], columnas: int) -> np.ndarray:
    """Imagen de códigos: ``_LIBRE`` donde la celda vale 0 (como en ``EspacioLaberinto``)
    y ``_PARED`` en cualquier otro valor y fuera de las filas más cortas."""
    codigos = np.full((len(matriz), columnas), _PARED, dtype=np.int8)
    for i, fila in enumerate(matriz):
        codigos[i, : len(fila)] = [_LIBRE if valor == 0 else _PARED for valor in fila]
    return codigos


def _como_celda(valor: object, filas: int, columnas: int) -> Celda | None:
    """``(fila, columna)`` si ``valor`` es un par de enteros dentro de la matriz."""
    if isinstance(valor, (tuple, list)) and len(valor) == 2:
        fila, columna = valor
        if all(type(parte) is int for parte in (fila, columna)):
            if 0 <= fila < filas and 0 <= columna < columnas:
                return (fila, columna)
    return None


def _celdas(valores: list | None, filas: int, columnas: int) -> list[Celda]:
    """Las celdas válidas de ``valores``, en orden."""
    celdas = (_como_celda(valor, filas, columnas) for valor in valores or [])
    return [celda for celda in celdas if celda is not None]


def _orden_de_expansion(
    resultado: ResultadoBusqueda | None, filas: int, columnas: int, hasta: int | None = None
) -> dict[Celda, int]:
    """``{celda: n}``, con n = posición de la celda en ``orden_expansion`` más uno.

    Se cuenta sobre la lista original (una celda inválida ocupa su lugar) y, si una
    celda aparece más de una vez, queda la primera. Con ``hasta`` solo cuentan las
    primeras ``hasta`` expansiones (el paso a paso).
    """
    orden: dict[Celda, int] = {}
    expandidas = (resultado.orden_expansion if resultado else None) or []
    for n, valor in enumerate(expandidas[:hasta], start=1):
        celda = _como_celda(valor, filas, columnas)
        if celda is not None:
            orden.setdefault(celda, n)
    return orden


def dibujar_laberinto(
    problema: ProblemaLaberinto,
    resultado: ResultadoBusqueda | None = None,
    inicio: Celda | None = None,
    objetivo: Celda | None = None,
    paso: int | None = None,
) -> Figure:
    """Figura del laberinto: paredes oscuras, celdas expandidas claras y la ruta en rojo.

    - El inicio y el objetivo (los argumentos o, si faltan, los del problema) van de color
      propio, encima de la ruta.
    - Con ``resultado`` y hasta 400 celdas, cada celda expandida lleva su número de orden
      (posición en ``orden_expansion`` más uno). Con más celdas solo se colorea.
    - Con ``paso`` (un entero; fuera de rango se ajusta) se dibuja el estado después de esa
      iteración: la celda actual de ``COLOR_ACTUAL``, la frontera amarilla y lo ya expandido
      verde. Sin ruta en rojo y con los números de orden solo hasta ese paso. Sin
      ``resultado``, sin pasos o con un ``paso`` que no es entero se dibuja como si no se
      hubiera pedido.
    - Una celda fuera de la matriz, una ruta vacía o ``resultado=None`` no lanzan
      excepciones. La figura se crea sin pyplot y no hay que cerrarla.
    """
    matriz = problema.matriz
    filas = len(matriz)
    columnas = max((len(fila) for fila in matriz), default=0)
    ancho = min(max(columnas * _LADO_CELDA, _ANCHO[0]), _ANCHO[1])
    alto = min(max(filas * _LADO_CELDA, _ALTO[0]), _ALTO[1])
    fig, ax = nueva_figura(ancho, alto)
    if filas == 0 or columnas == 0:
        ax.set_axis_off()
        ax.set_title(texto_seguro("Laberinto vacío"), fontsize=10)
        return fig

    inicio = problema.inicio if inicio is None else inicio
    objetivo = problema.objetivo if objetivo is None else objetivo
    situacion = situacion_del_paso(resultado, paso)
    orden = _orden_de_expansion(
        resultado, filas, columnas, None if situacion is None else situacion.indice + 1
    )
    ruta = [] if situacion else _celdas(resultado.ruta if resultado else None, filas, columnas)

    codigos = _codigos_de_la_matriz(matriz, columnas)
    if situacion is None:
        for celda in orden:
            codigos[celda] = _VISITADA
    else:
        _pintar_el_paso(codigos, situacion, filas, columnas)
    for celda in ruta:
        codigos[celda] = _RUTA
    celda_objetivo = _como_celda(objetivo, filas, columnas)
    celda_inicio = _como_celda(inicio, filas, columnas)
    if celda_objetivo is not None:
        codigos[celda_objetivo] = _OBJETIVO
    if celda_inicio is not None:  # el inicio gana si coincide con el objetivo
        codigos[celda_inicio] = _INICIO
    celda_actual = _como_celda(situacion.actual, filas, columnas) if situacion else None
    if celda_actual is not None:  # la celda que se expande gana a todo
        codigos[celda_actual] = _ACTUAL

    ax.imshow(
        codigos, cmap=ListedColormap(_COLORES), vmin=-0.5, vmax=len(_COLORES) - 0.5,
        interpolation="nearest", aspect="equal",
    )
    con_numeros = filas * columnas <= MAX_CELDAS_NUMEROS
    if con_numeros:
        _cuadricula(ax, filas, columnas)
        letra = 10 if filas * columnas <= 100 else 7
        for (fila, columna), n in orden.items():
            oscura = codigos[fila, columna] in (_RUTA, _ACTUAL)
            ax.text(
                columna, fila, texto_seguro(n), ha="center", va="center", fontsize=letra,
                color="white" if oscura else "black",
            )
    aviso = None
    if not con_numeros:
        ax.set_axis_off()
        if orden:
            aviso = f"{filas}×{columnas} celdas: se omiten los números de orden"
    if situacion is None:
        titular(ax, resultado, aviso)
    else:  # "Sin camino" solo al llegar al final: antes sería adelantar el resultado
        titular(ax, resultado if situacion.es_la_ultima else None, aviso_del_paso(situacion, aviso))

    agregar_leyenda(
        fig, _entradas_de_leyenda(celda_inicio, celda_objetivo, ruta, orden, situacion)
    )
    return fig


def _pintar_el_paso(codigos: np.ndarray, situacion: Situacion, filas: int, columnas: int) -> None:
    """Lo explorado y la frontera de ``situacion`` sobre ``codigos`` (la frontera gana)."""
    for estados, codigo in ((situacion.explorados, _EXPLORADA), (situacion.frontera, _FRONTERA)):
        for estado in estados:
            celda = _como_celda(estado, filas, columnas)
            if celda is not None:
                codigos[celda] = codigo


def _cuadricula(ax: Axes, filas: int, columnas: int) -> None:
    """Líneas finas entre celdas, sin marcas ni números en los ejes."""
    ax.set_xticks(np.arange(-0.5, columnas, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, filas, 1), minor=True)
    ax.grid(which="minor", color=COLOR_CUADRICULA, linewidth=0.6)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for borde in ax.spines.values():
        borde.set_visible(False)


def _entradas_de_leyenda(
    inicio: Celda | None,
    objetivo: Celda | None,
    ruta: list[Celda],
    orden: dict[Celda, int],
    situacion: Situacion | None = None,
) -> list[tuple[str, str]]:
    """Solo lo que aparece en el dibujo; en el paso a paso, los tres colores del paso
    (siempre, porque explican cómo leer la figura)."""
    entradas = []
    if inicio is not None:
        entradas.append(("Inicio", COLOR_INICIO))
    if objetivo is not None:
        entradas.append(("Objetivo", COLOR_OBJETIVO))
    if situacion is not None:
        entradas += [
            ("Actual", COLOR_ACTUAL),
            ("Frontera", COLOR_FRONTERA),
            ("Explorado", COLOR_EXPLORADO),
        ]
    if ruta:
        entradas.append(("Ruta", COLOR_RUTA))
    if orden and situacion is None:
        entradas.append(("Expandida", COLOR_VISITADO))
    entradas.append(("Pared", COLOR_PARED))
    return entradas
