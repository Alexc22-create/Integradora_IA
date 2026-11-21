"""Modelos de datos compartidos por todos los módulos de la aplicación."""
from dataclasses import dataclass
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
    """Laberinto como matriz de enteros con inicio y objetivo opcionales."""

    matriz: list[list[int]]
    inicio: tuple[int, int] | None = None
    objetivo: tuple[int, int] | None = None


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
class ProblemaOptimizacion:
    """Función a maximizar o minimizar con variables acotadas y restricciones."""

    objetivo: Literal["max", "min"]
    funcion: str
    variables: dict[str, Variable]
    restricciones: list[str]
    parametros: ParametrosGA


Problema = ProblemaGrafo | ProblemaLaberinto | ProblemaOptimizacion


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
