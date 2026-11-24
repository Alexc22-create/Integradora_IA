"""Registro de los pasos y del resultado de una búsqueda, y su tabla de iteraciones.

Los algoritmos llenan ``Paso`` y ``ResultadoBusqueda`` con estados "en crudo";
``pasos_a_dataframe`` es el único lugar que los convierte en el texto de la
tabla que muestra la interfaz.

También viven aquí las piezas que comparten todos los algoritmos y que no
dependen de cómo recorre cada uno la frontera: el costo de una ruta, la
validación de inicio y objetivo, el resultado de una búsqueda que no llega a
empezar, la reconstrucción de la ruta a partir de los padres, el registro acotado
de los pasos (``RegistroDePasos``), el cierre del resultado de una búsqueda que
sí corrió (``resultado_final``) y la h(n) de Greedy y A* con las notas de los nodos
que no la declaran (``HeuristicaConsultada``).
"""
import math
from dataclasses import dataclass, field

import pandas as pd

from integradora.busqueda.espacio import Estado, EspacioBusqueda


@dataclass
class Paso:
    """Una iteración de la búsqueda, tal como se muestra en la tabla.

    ``extra`` guarda los valores propios de cada algoritmo (g, h, f, ...), que
    las columnas de ``COLUMNAS_POR_ALGORITMO`` pueden nombrar por su clave.
    """

    iteracion: int
    actual: Estado
    frontera_antes: list
    vecinos: list
    agregados: list
    frontera_despues: list
    visitados: list
    extra: dict = field(default_factory=dict)


@dataclass
class ResultadoBusqueda:
    """Lo que devuelve un algoritmo de búsqueda.

    Los algoritmos solo llenan hasta ``generados`` (y ``notas``). Los demás campos los pone
    la comparativa (``ejecutar_comparativa``): el ``tiempo_s`` medido, la ``memoria_kib`` de
    pico y de qué corrida viene el resultado (``inicio``, ``objetivo`` y la ``huella`` del
    problema), para saber si dos resultados se pueden comparar. Valen ``None`` mientras no
    se hayan medido o anotado.
    """

    algoritmo: str
    encontrada: bool
    ruta: list[Estado] | None
    costo: float | None
    orden_expansion: list[Estado]
    pasos: list[Paso]
    expansiones: int
    generados: int
    tiempo_s: float | None = None
    notas: list[str] = field(default_factory=list)
    memoria_kib: float | None = None
    inicio: Estado | None = None
    objetivo: Estado | None = None
    huella: str | None = None


# Columnas de traza que pide el manual del proyecto (§8.2) para cada algoritmo. Todas
# incluyen las mínimas del manual; las demás (``Vecinos``, ``Agregados``, ``Mejores costos``…)
# son las de las tablas de clase. ``Padre`` es el del nodo extraído: quien lo metió en la
# frontera con el costo que tenía al salir (el inicio no tiene: se muestra "—").
#
# BFS y DFS (diseño §6.3): las mismas columnas.
_COLUMNAS_BASE = [
    "Paso",
    "Frontera antes",
    "Nodo extraído",
    "Padre",
    "Vecinos",
    "Agregados",
    "Frontera después",
    "Visitados",
]

# Columnas de UCS: la frontera con sus prioridades (g, nodo), el g del nodo extraído y qué
# vecinos mejoraron su costo y con qué padre (``E: 9 → 6 (padre B → C)``).
_COLUMNAS_UCS = [
    "Paso",
    "Frontera (g, nodo)",
    "Nodo extraído",
    "Padre",
    "g",
    "Vecinos con nuevo costo",
    "Actualización de costos y padres",
    "Mejores costos",
]

# Columnas de Greedy: las de BFS con la h del nodo expandido tras su padre. Sus dos fronteras
# (``Frontera antes`` y ``Frontera después``) son la cola de prioridad como pares ``(h, nodo)``
# ordenados.
_COLUMNAS_GREEDY = [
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

# Columnas de A*: las de BFS con g, h y f del nodo expandido tras su padre, y los padres que
# cambiaron en esa expansión (``C: padre A → D``). Sus dos fronteras son la cola de prioridad
# como pares ``(f, nodo)``, en el orden en que saldrían de ella (por f, luego por h y luego
# por nodo).
_COLUMNAS_ASTAR = [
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

# Columnas de la tabla de cada algoritmo, en orden. Cada tarea de algoritmo añade
# la suya. Un nombre que está en ``_CAMPOS_PASO`` se lee del campo del ``Paso``;
# cualquier otro nombre se lee de ``Paso.extra`` (con ese mismo nombre como clave, salvo
# que ``_CLAVES_DE_EXTRA`` le dé otra).
COLUMNAS_POR_ALGORITMO: dict[str, list[str]] = {
    "BFS": list(_COLUMNAS_BASE),
    "DFS": list(_COLUMNAS_BASE),
    "UCS": list(_COLUMNAS_UCS),
    "Greedy": list(_COLUMNAS_GREEDY),
    "A*": list(_COLUMNAS_ASTAR),
}

# Cómo se escribe el padre del nodo inicial (que no tiene) en la columna ``Padre``.
SIN_PADRE = "—"

# Columna de la tabla -> campo de ``Paso`` del que se lee.
_CAMPOS_PASO = {
    "Paso": "iteracion",
    "Frontera antes": "frontera_antes",
    "Frontera (g, nodo)": "frontera_antes",  # UCS: la cola de prioridad, como (g, nodo) ordenados
    "Nodo extraído": "actual",  # BFS, DFS y UCS
    "Nodo expandido": "actual",  # Greedy y A*
    "Vecinos": "vecinos",
    "Agregados": "agregados",
    "Frontera después": "frontera_despues",
    "Visitados": "visitados",
}

# Columna de la tabla -> clave de ``Paso.extra`` cuando no se llaman igual.
_CLAVES_DE_EXTRA = {
    "Mejores costos": "mejor_costo",
    "Padre": "padre",
}


def costo_de_ruta(espacio: EspacioBusqueda, ruta: list[Estado]) -> float:
    """Suma de los costos de las aristas de ``ruta``.

    Lanza ``ValueError`` si dos estados consecutivos no están unidos por una arista.
    """
    total = 0.0
    for origen, destino in zip(ruta, ruta[1:]):
        costo = next((c for vecino, c in espacio.vecinos(origen) if vecino == destino), None)
        if costo is None:
            raise ValueError(
                f"No hay una arista de {espacio.nombre(origen)} a {espacio.nombre(destino)}."
            )
        total += costo
    return total


# Nota de todo algoritmo que agota la frontera sin llegar al objetivo.
NOTA_SIN_RUTA = "No existe ruta del inicio al objetivo"


def describir_estado(estado: object) -> str:
    """Texto de ``estado`` para un mensaje; no falla con ningún valor.

    Una cadena se muestra tal cual y cualquier otro valor con ``repr``: un dato que
    no es un estado (``None``, un diccionario, una tupla de tres números) se ve
    como lo que es, sin pasar por ``espacio.nombre``, que solo entiende estados.
    """
    return estado if isinstance(estado, str) else repr(estado)


def problemas_de_entrada(espacio: EspacioBusqueda, inicio: Estado, objetivo: Estado) -> list[str]:
    """Una nota por cada extremo (inicio u objetivo) que no es un estado del espacio.

    Un nodo que no existe, una pared del laberinto o una celda fuera de la matriz
    no son estados. Si ambos extremos son válidos devuelve una lista vacía.
    """
    estados = espacio.estados()
    return [
        f"El {rol} {describir_estado(estado)} no es un estado del problema "
        "(no existe o está bloqueado)."
        for rol, estado in (("inicio", inicio), ("objetivo", objetivo))
        if estado not in estados
    ]


def resultado_entrada_invalida(
    algoritmo: str, notas: list[str], problemas: list[str]
) -> ResultadoBusqueda:
    """Resultado de una búsqueda que no llega a empezar porque inicio u objetivo no valen.

    No se encuentra nada y no se expande ni se genera nada; ``notas`` (las propias
    del algoritmo) van antes que los ``problemas`` de ``problemas_de_entrada``.
    """
    return ResultadoBusqueda(
        algoritmo=algoritmo,
        encontrada=False,
        ruta=None,
        costo=None,
        orden_expansion=[],
        pasos=[],
        expansiones=0,
        generados=0,
        notas=notas + problemas,
    )


def reconstruir_ruta(padre: dict[Estado, Estado | None], objetivo: Estado) -> list[Estado]:
    """Ruta del inicio al objetivo, siguiendo los padres desde el objetivo.

    ``padre`` da, de cada nodo alcanzado, el nodo desde el que se llegó a él; el
    del inicio es ``None``.
    """
    ruta: list[Estado] = []
    nodo: Estado | None = objetivo
    while nodo is not None:
        ruta.append(nodo)
        nodo = padre[nodo]
    ruta.reverse()
    return ruta


# Cuántos pasos (filas de la tabla) se guardan como máximo en un resultado. Cada paso
# lleva copias de la frontera y de los visitados (y UCS también de los mejores costos),
# así que guardarlos todos crece con el cuadrado del tamaño del espacio: un laberinto
# libre de 100 x 100 llegaba a 3 GB. Más allá del tope el algoritmo sigue corriendo
# completo (la ruta, el costo y los conteos no cambian), pero ya no arma más pasos.
MAX_PASOS_REGISTRADOS = 2000

# Las notas de UCS, Greedy y A* por una entrada que se ignora empiezan así. La interfaz las
# agrupa y las acota porque su número crece con la entrada (``mostrar_notas`` en ``app.py``).
PREFIJO_ENTRADA_IGNORADA = "Entrada ignorada"

# La nota que avisa de que los pasos se recortaron empieza así (ver ``resultado_final``).
PREFIJO_TOPE_DE_PASOS = "Solo se registraron los primeros"


class RegistroDePasos:
    """Los pasos de una búsqueda, con el tope ``MAX_PASOS_REGISTRADOS``.

    Con ``registrar=False`` no guarda nada ni cuenta nada (``activo`` es siempre falso).
    Con ``registrar=True`` guarda los primeros ``MAX_PASOS_REGISTRADOS`` pasos; los
    siguientes no se guardan y quedan contados en ``omitidos``. Los algoritmos
    preguntan ``activo`` al inicio de cada iteración y solo arman el ``Paso`` (y las
    copias de la frontera y de los visitados que lleva) si es verdadero; si no, llaman
    a ``omitir()``. El tope se lee al usarlo, no al crear el registro.
    """

    def __init__(self, registrar: bool) -> None:
        self._registrar = registrar
        self.pasos: list[Paso] = []
        self.omitidos = 0

    @property
    def activo(self) -> bool:
        """Si hace falta armar el siguiente paso: se registra y aún no se llegó al tope."""
        return self._registrar and len(self.pasos) < MAX_PASOS_REGISTRADOS

    def agregar(self, paso: Paso) -> None:
        """Guarda ``paso`` si se registra y cabe; si ya no cabe, lo cuenta como omitido."""
        if not self._registrar:
            return
        if len(self.pasos) < MAX_PASOS_REGISTRADOS:
            self.pasos.append(paso)
        else:
            self.omitidos += 1

    def omitir(self) -> None:
        """Cuenta una iteración cuyo paso no se armó porque ya se llegó al tope."""
        if self._registrar:
            self.omitidos += 1


def resultado_final(
    algoritmo: str,
    espacio: EspacioBusqueda,
    objetivo: Estado,
    *,
    encontrada: bool,
    padre: dict[Estado, Estado | None],
    orden_expansion: list[Estado],
    registro: RegistroDePasos,
    generados: int,
    notas: list[str],
    interrumpida: bool = False,
) -> ResultadoBusqueda:
    """Cierre común de una búsqueda que sí corrió: la ruta, su costo y el resultado.

    Si ``encontrada``, la ruta sale de seguir ``padre`` desde ``objetivo`` y su costo
    es el de sus aristas en ``espacio``. Si no, no hay ruta ni costo y se añade
    ``NOTA_SIN_RUTA`` al final de las notas, salvo que la búsqueda haya quedado
    ``interrumpida`` antes de agotar la frontera (UCS con un costo negativo): entonces
    no se sabe si existe ruta y la nota que explica el corte ya va en ``notas``. Las
    expansiones son las de ``orden_expansion``. Los ``pasos`` son los de ``registro``.

    Si el ``registro`` omitió pasos por el tope, se añade una nota que lo avisa
    (``PREFIJO_TOPE_DE_PASOS``). Va después de las notas propias del algoritmo y antes
    de la primera nota ``PREFIJO_ENTRADA_IGNORADA`` (sin reordenar ninguna), o al final
    de ``notas`` si no hay ninguna; ``NOTA_SIN_RUTA`` siempre queda al final. Con
    ``registrar=False`` nunca hay nota: quien no pide los pasos no necesita el aviso.

    No modifica ``notas`` ni comparte la lista con el resultado.
    """
    notas = list(notas)
    if registro.omitidos:
        nota_tope = (
            f"{PREFIJO_TOPE_DE_PASOS} {MAX_PASOS_REGISTRADOS} pasos de {len(orden_expansion)}; "
            "el algoritmo corrió completo."
        )
        posicion = next(
            (i for i, nota in enumerate(notas) if nota.startswith(PREFIJO_ENTRADA_IGNORADA)),
            len(notas),
        )
        notas.insert(posicion, nota_tope)

    if encontrada:
        ruta = reconstruir_ruta(padre, objetivo)
        costo = costo_de_ruta(espacio, ruta)
    else:
        ruta, costo = None, None
        if not interrumpida:
            notas.append(NOTA_SIN_RUTA)

    return ResultadoBusqueda(
        algoritmo=algoritmo,
        encontrada=encontrada,
        ruta=ruta,
        costo=costo,
        orden_expansion=orden_expansion,
        pasos=registro.pasos,
        expansiones=len(orden_expansion),
        generados=generados,
        notas=notas,
    )


def condicion_de_terminacion(res: ResultadoBusqueda) -> str:
    """Por qué terminó la búsqueda (manual §8.3, evidencia 6), en una frase.

    ``Objetivo alcanzado``; ``No existe ruta (frontera vacía)`` si agotó la frontera sin
    llegar; ``Búsqueda interrumpida antes de agotar la frontera`` si el algoritmo se detuvo
    por otra razón (UCS con un costo negativo; la nota del resultado dice cuál);
    ``No empezó`` si el inicio o el objetivo no son estados. Si el registro de pasos se
    recortó, se añade que el algoritmo sí corrió completo: el tope solo acorta la tabla.
    """
    if res.encontrada:
        condicion = "Objetivo alcanzado"
    elif NOTA_SIN_RUTA in res.notas:
        condicion = "No existe ruta (frontera vacía)"
    elif res.expansiones == 0 and res.generados == 0:
        condicion = "No empezó: el inicio o el objetivo no son válidos"
    else:
        condicion = "Búsqueda interrumpida antes de agotar la frontera"
    if any(nota.startswith(PREFIJO_TOPE_DE_PASOS) for nota in res.notas):
        condicion += (
            f" (límite de pasos registrados: la tabla muestra solo los primeros "
            f"{len(res.pasos)} de {res.expansiones}; el algoritmo corrió completo)"
        )
    return condicion


def formatear_numero(valor: float) -> str:
    """Número como se muestra en tablas y notas: ``9.0`` -> ``9``, ``2.5`` -> ``2.5``.

    Los infinitos se escriben ``∞`` y ``-∞`` (la h de un nodo sin heurística declarada
    es infinita en Greedy y en A*). Es el único lugar que decide cómo se escribe un número
    dentro de un texto.
    """
    if valor == math.inf:
        return "∞"
    if valor == -math.inf:
        return "-∞"
    return f"{valor:g}"


# La nota de los nodos sin h declarada empieza así; a continuación van sus nombres.
PREFIJO_SIN_H = "Sin h declarada (se trata como infinita): "

# Cuántos nombres de nodos sin h se escriben en su nota; el resto se cuenta ("y N más").
MAX_NOMBRES_SIN_H = 5


class HeuristicaConsultada:
    """h(n) hacia ``objetivo`` tal como la usan Greedy y A*, con las notas de sus huecos.

    Se llama con un nodo y devuelve su h como ``float``. Cada nodo se le pregunta al
    ``espacio`` una sola vez. Un grafo puede declarar h solo para algunos nodos: el que
    no la tiene (``espacio.heuristica`` devuelve ``None``) vale infinito, así que sale de
    la frontera después de todos los que sí la tienen. La excepción es el propio
    ``objetivo``: h(objetivo, objetivo) = 0 por definición, y con infinito saldría el
    último y la tabla no tendría sentido; sin h declarada vale 0. Un valor que el
    archivo sí declara se respeta tal cual.

    ``notas()`` da, de lo que se ha consultado hasta ahora y en este orden: la nota del
    objetivo sin h (si hubo) y una sola nota de los nodos sin h con sus primeros
    ``MAX_NOMBRES_SIN_H`` nombres, en el orden en que se consultaron. Un nodo que la
    búsqueda no llega a consultar no aparece en ninguna.
    """

    def __init__(self, espacio: EspacioBusqueda, objetivo: Estado) -> None:
        self._espacio = espacio
        self._objetivo = objetivo
        self._valores: dict[Estado, float] = {}
        self._sin_h: list[Estado] = []
        self._objetivo_sin_h = False

    def __call__(self, nodo: Estado) -> float:
        valor = self._valores.get(nodo)
        if valor is None:
            declarada = self._espacio.heuristica(nodo, self._objetivo)
            if declarada is not None:
                valor = float(declarada)
            elif nodo == self._objetivo:
                valor = 0.0
                self._objetivo_sin_h = True
            else:
                valor = math.inf
                self._sin_h.append(nodo)
            self._valores[nodo] = valor
        return valor

    def notas(self) -> list[str]:
        """La nota del objetivo sin h y la de los nodos sin h, las que haya, en ese orden."""
        notas = []
        if self._objetivo_sin_h:
            notas.append(
                f"El objetivo {self._espacio.nombre(self._objetivo)} no tiene h declarada: "
                "se toma h = 0"
            )
        if self._sin_h:
            nombres = ", ".join(self._espacio.nombre(n) for n in self._sin_h[:MAX_NOMBRES_SIN_H])
            resto = len(self._sin_h) - MAX_NOMBRES_SIN_H
            notas.append(PREFIJO_SIN_H + nombres + (f" y {resto} más" if resto > 0 else ""))
        return notas


def _es_celda(valor: object) -> bool:
    """Un estado de laberinto: ``(fila, columna)`` con dos enteros."""
    return (
        isinstance(valor, tuple)
        and len(valor) == 2
        and all(isinstance(parte, int) for parte in valor)
    )


def _texto(valor: object, espacio: EspacioBusqueda) -> str:
    """Texto de un elemento: estados por su nombre, listas como ``[B, C]``.

    Los números decimales que van dentro de listas, tuplas y diccionarios se
    escriben con ``formatear_numero`` (``(2.0, B)`` -> ``(2, B)``) y un diccionario
    como ``A: 0, B: 2``, en el orden en que se insertó.
    """
    if isinstance(valor, list):
        return "[" + ", ".join(_texto(elemento, espacio) for elemento in valor) + "]"
    if _es_celda(valor):
        return espacio.nombre(valor)
    if isinstance(valor, tuple):  # p. ej. (g, nodo) en la frontera de UCS
        return "(" + ", ".join(_texto(elemento, espacio) for elemento in valor) + ")"
    if isinstance(valor, dict):  # p. ej. el mejor costo conocido de cada nodo en UCS
        return ", ".join(
            f"{_texto(clave, espacio)}: {_texto(elemento, espacio)}"
            for clave, elemento in valor.items()
        )
    if isinstance(valor, float):
        return formatear_numero(valor)
    return str(valor)


def _celda(valor: object, espacio: EspacioBusqueda) -> object:
    """Valor de una celda de la tabla: listas, tuplas y diccionarios pasan a texto.

    Un número suelto se deja igual, para que su columna siga siendo numérica.
    """
    if isinstance(valor, (list, tuple, dict)):
        return _texto(valor, espacio)
    return valor


def pasos_a_dataframe(
    res: ResultadoBusqueda, espacio: EspacioBusqueda, max_filas: int = 500
) -> tuple[pd.DataFrame, bool]:
    """Tabla de iteraciones de ``res`` y si se recortó por superar ``max_filas``.

    Las columnas salen de ``COLUMNAS_POR_ALGORITMO[res.algoritmo]``. Si hay más
    de ``max_filas`` pasos se conservan los primeros ``max_filas`` y el segundo
    valor es ``True`` (la interfaz es quien avisa al usuario). Lanza
    ``ValueError`` si el algoritmo no tiene columnas registradas.

    Un número suelto se deja como número para que su columna siga siendo numérica,
    salvo que algún valor de la columna sea infinito (la h de un nodo sin heurística
    en Greedy): una columna con floats y textos mezclados no se puede pasar a Arrow
    (``st.dataframe``), así que esa columna se escribe entera como texto, con ``∞``.
    """
    if max_filas < 0:
        raise ValueError("max_filas no puede ser negativo.")
    if res.algoritmo not in COLUMNAS_POR_ALGORITMO:
        raise ValueError(
            f'No hay columnas definidas para el algoritmo "{res.algoritmo}".'
        )
    columnas = COLUMNAS_POR_ALGORITMO[res.algoritmo]
    filas = []
    for paso in res.pasos[:max_filas]:
        fila = {}
        for columna in columnas:
            if columna in _CAMPOS_PASO:
                valor = getattr(paso, _CAMPOS_PASO[columna])
            else:
                valor = paso.extra.get(_CLAVES_DE_EXTRA.get(columna, columna))
            if columna == "Padre" and valor is None:  # el inicio no tiene padre
                valor = SIN_PADRE
            fila[columna] = _celda(valor, espacio)
        filas.append(fila)
    for columna in columnas:
        if any(isinstance(fila[columna], float) and math.isinf(fila[columna]) for fila in filas):
            for fila in filas:
                if fila[columna] is not None:  # una celda sin valor sigue vacía
                    fila[columna] = _texto(fila[columna], espacio)
    return pd.DataFrame(filas, columns=columnas), len(res.pasos) > max_filas
