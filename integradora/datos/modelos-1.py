"""Modelos de datos compartidos por todos los módulos de la aplicación."""
import copy
import math
from dataclasses import dataclass, field, replace
from typing import Literal


@dataclass
class Incidencia:
    """Problema detectado al cargar o validar un archivo JSON."""

    severidad: Literal["error", "advertencia"]
    ubicacion: str
    mensaje: str
    sugerencia: str = ""


@dataclass
class Heuristica:
    """Valores heurísticos h(n) de cada nodo hacia un nodo objetivo."""

    objetivo: str
    valores: dict[str, float]


def contar_alcanzables(inicio: str, vecinos: dict) -> int:
    """Nodos alcanzables desde ``inicio`` (recorrido iterativo, sin recursión)."""
    vistos = {inicio}
    pila = [inicio]
    while pila:
        actual = pila.pop()
        for siguiente in vecinos[actual]:
            if siguiente not in vistos:
                vistos.add(siguiente)
                pila.append(siguiente)
    return len(vistos)


def es_arbol(adyacencia: dict[str, dict[str, float]], dirigido: bool) -> bool:
    """Árbol: conexo con n-1 aristas, o dirigido con una sola raíz y un padre por nodo.

    Los bucles no cuentan: el validador los elimina, y quitarlos no debe cambiar
    el tipo del grafo.
    """
    if not adyacencia:
        return False
    if dirigido:
        padres = dict.fromkeys(adyacencia, 0)
        for origen, destinos in adyacencia.items():
            for destino in destinos:
                if destino != origen:
                    padres[destino] += 1
        raices = [nodo for nodo, cantidad in padres.items() if cantidad == 0]
        if len(raices) != 1 or any(cantidad > 1 for cantidad in padres.values()):
            return False
        return contar_alcanzables(raices[0], adyacencia) == len(adyacencia)

    vecinos: dict[str, set[str]] = {nodo: set() for nodo in adyacencia}
    aristas: set[frozenset[str]] = set()
    for origen, destinos in adyacencia.items():
        for destino in destinos:
            if destino == origen:
                continue
            vecinos[origen].add(destino)
            vecinos[destino].add(origen)
            aristas.add(frozenset((origen, destino)))
    if len(aristas) != len(adyacencia) - 1:
        return False
    return contar_alcanzables(next(iter(adyacencia)), vecinos) == len(adyacencia)


def agregar_inversas(
    adyacencia: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Copia de la adyacencia con la arista inversa (mismo costo) de toda arista que no la tenga.

    Las inversas que ya existen no se tocan, aunque cuesten otra cosa. No modifica la entrada.
    """
    copia = copy.deepcopy(adyacencia)
    for origen, destinos in adyacencia.items():
        for destino, costo in destinos.items():
            copia.setdefault(destino, {}).setdefault(origen, costo)
    return copia


@dataclass
class ProblemaGrafo:
    """Grafo o árbol como lista de adyacencia ``{origen: {destino: costo}}``.

    Si el problema no trae costos, cada arista vale ``1.0``.
    """

    adyacencia: dict[str, dict[str, float]]
    dirigido: bool
    ponderado: bool
    tipo: Literal["arbol", "grafo"]
    heuristica: Heuristica | None = None
    posiciones: dict[str, tuple[float, float]] | None = None
    inicio: str | None = None
    objetivo: str | None = None
    # Cierto si el JSON trae el campo ``dirigido``; si no, la dirección se dedujo de las
    # aristas y la interfaz le pregunta al usuario (manual §5 y §6).
    direccion_declarada: bool = False

    @property
    def es_simetrico(self) -> bool:
        """Toda arista tiene su inversa con el mismo costo (compatible con no dirigido)."""
        return all(
            self.adyacencia.get(destino, {}).get(origen) == costo
            for origen, destinos in self.adyacencia.items()
            for destino, costo in destinos.items()
        )

    def con_direccion(self, dirigido: bool) -> "ProblemaGrafo":
        """Copia del grafo con la dirección indicada por el usuario.

        ``False`` agrega las aristas inversas que falten con el mismo costo (las que ya
        existen no se tocan); ``True`` conserva las aristas tal como están. En ambos casos
        ``direccion_declarada`` queda en ``True`` y ``tipo`` se vuelve a calcular. No
        modifica el original.
        """
        adyacencia = copy.deepcopy(self.adyacencia) if dirigido else agregar_inversas(self.adyacencia)
        return replace(
            self,
            adyacencia=adyacencia,
            dirigido=dirigido,
            tipo="arbol" if es_arbol(adyacencia, dirigido) else "grafo",
            direccion_declarada=True,
        )

    @property
    def tiene_costos_negativos(self) -> bool:
        """Indica si alguna arista tiene un costo menor que cero."""
        return any(
            costo < 0
            for vecinos in self.adyacencia.values()
            for costo in vecinos.values()
        )


@dataclass
class ProblemaLaberinto:
    """Laberinto como matriz de enteros con inicio y objetivo opcionales.

    ``movimientos`` son los desplazamientos autorizados: 4 (arriba, abajo, izquierda,
    derecha) u 8 (más las cuatro diagonales). Cada movimiento recto cuesta
    ``costo_movimiento`` y cada diagonal ``costo_diagonal`` (``None``: lo mismo que el recto).
    Una diagonal puede pasar entre dos paredes que se tocan por la esquina: no se exige
    "no cortar esquinas".
    """

    matriz: list[list[int]]
    inicio: tuple[int, int] | None = None
    objetivo: tuple[int, int] | None = None
    movimientos: Literal[4, 8] = 4
    costo_movimiento: float = 1.0
    costo_diagonal: float | None = None

    @property
    def costo_de_diagonal(self) -> float:
        """Lo que cuesta un movimiento diagonal: ``costo_diagonal`` o, si no hay, el recto."""
        return self.costo_movimiento if self.costo_diagonal is None else self.costo_diagonal


@dataclass
class Variable:
    """Variable de decisión de un problema de optimización."""

    min: float
    max: float
    tipo: Literal["real", "entero"] = "real"


@dataclass
class ParametrosGA:
    """Parámetros del algoritmo genético."""

    poblacion: int = 60
    generaciones: int = 120
    prob_cruce: float = 0.8
    prob_mutacion: float = 0.1
    elitismo: int = 2
    semilla: int = 42


@dataclass
class ParametrosHC:
    """Parámetros del Hill Climbing (ascenso de colina con laterales y reinicios).

    ``max_laterales`` es cuántos movimientos laterales seguidos (a un vecino con el mismo
    valor) se permiten antes de dar la meseta por perdida; ``reinicios`` es cuántas veces se
    vuelve a empezar desde un estado al azar después del primer intento; ``max_iteraciones``
    es el tope de pasos en total; ``paso_relativo`` es el tamaño del paso de una variable
    real, como fracción de su rango (las variables enteras y el paisaje avanzan de uno en uno).
    La semilla no está aquí: es la del problema (``problema.parametros.semilla``), la misma
    que usa el genético, para que ambos se comparen bajo las mismas condiciones.
    """

    max_laterales: int = 5
    reinicios: int = 5
    max_iteraciones: int = 1000
    paso_relativo: float = 0.01


@dataclass
class ProblemaOptimizacion:
    """Función a maximizar o minimizar con variables acotadas y restricciones."""

    objetivo: Literal["max", "min"]
    funcion: str
    variables: dict[str, Variable]
    restricciones: list[str]
    parametros: ParametrosGA


@dataclass
class ProblemaPaisaje:
    """Paisaje discreto del manual §4.5: un valor por estado ``x = min + i·paso``.

    ``valores[i]`` es el valor de la función objetivo en el estado ``i``. El JSON del
    manual no dice si se maximiza o se minimiza, así que ``objetivo`` vale ``"max"`` por
    omisión y el usuario lo cambia en pantalla.
    """

    dominio_min: float
    dominio_max: float
    paso: float
    valores: list[float]
    objetivo: Literal["max", "min"] = "max"
    parametros: ParametrosGA = field(
        default_factory=lambda: ParametrosGA(poblacion=20, generaciones=40)
    )

    @property
    def n(self) -> int:
        """Número de estados."""
        return len(self.valores)

    @property
    def estados(self) -> list[float]:
        """Los valores de ``x``, con 15 cifras significativas para no arrastrar el error de
        coma flotante (``0.1 + 0.1 + 0.1`` valdría ``0.30000000000000004``) ni juntar
        estados cuando el paso es muy pequeño."""
        return [float(f"{self.dominio_min + i * self.paso:.15g}") for i in range(self.n)]


def estados_esperados(minimo: float, maximo: float, paso: float) -> float:
    """Cuántos estados tiene un dominio (``inf`` si no es finito); no construye la lista."""
    if paso <= 0 or maximo < minimo:
        return 0.0
    cociente = (maximo - minimo) / paso
    return math.floor(cociente + 1e-9) + 1 if math.isfinite(cociente) else math.inf


Problema = ProblemaGrafo | ProblemaLaberinto | ProblemaOptimizacion | ProblemaPaisaje


@dataclass
class ResultadoCarga:
    """Resultado de cargar un archivo: el problema (si es válido) y sus incidencias."""

    problema: Problema | None
    incidencias: list[Incidencia]

    @property
    def ok(self) -> bool:
        """Hay un problema cargado y ninguna incidencia de severidad ``error``."""
        return self.problema is not None and not any(
            incidencia.severidad == "error" for incidencia in self.incidencias
        )
