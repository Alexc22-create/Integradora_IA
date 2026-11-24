"""Algoritmo genético de codificación real para los problemas de optimización.

Cada individuo es un vector de números reales, uno por variable, dentro de los
límites del archivo (las variables ``entero`` se redondean). La selección es por
torneo (k=3), el cruce es BLX-α (α=0.5), la mutación es gaussiana (σ = 10 % del
rango de la variable) y los mejores individuos pasan sin cambios (elitismo).

Internamente se **maximiza** siempre: para ``min`` se niega el valor de la
función. Lo que se informa, en cambio, es el valor real de la función. Las
restricciones se tratan por penalización: ``fitness = valor - 1000 × violación
total`` (con el signo de la función ya aplicado). Como la penalización no depende
de la escala de la función, con una función de valores enormes un individuo que
viola una restricción puede seguir ganando; ``factible`` dice si el mejor
individuo cumple las restricciones.

Si evaluar un individuo lanza ``OverflowError``, ``ZeroDivisionError`` o
``ValueError`` (el contrato de las expresiones compiladas), ese individuo vale
menos que cualquiera (fitness ``-inf``) y nunca es factible; si ninguno se puede
evaluar, el mejor fitness que se informa es ``nan``.

La corrida es determinista: depende solo de la semilla (``random.Random``).

También resuelve un **paisaje discreto** (``ProblemaPaisaje``, manual §4.5): el individuo es
``{"x": valor}``, internamente el índice entero del estado (``0 … n-1``) y su fitness es
``valores[i]``; los cruces y mutaciones trabajan sobre el índice y el resultado siempre
devuelve un ``x`` del dominio.
"""
import math
import random
import time
from dataclasses import dataclass

import pandas as pd

from integradora.busqueda.resultado import formatear_numero
from integradora.datos.modelos import ParametrosGA, ProblemaOptimizacion, ProblemaPaisaje
from integradora.optimizacion.expresiones import compilar_funcion, compilar_restriccion

ALFA_BLX = 0.5
TAMANO_TORNEO = 3
FRACCION_SIGMA = 0.10
PENALIZACION = 1000.0
# El mejor individuo es factible si su violación total no pasa de esto (los reales
# casi nunca cumplen una igualdad exacta).
TOLERANCIA_FACTIBLE = 1e-6
# Una generación "ya convergió" si su mejor valor está a esta distancia relativa del final.
TOLERANCIA_CONVERGENCIA = 1e-6

_ERRORES_DE_EVALUACION = (OverflowError, ZeroDivisionError, ValueError)
_MIN_TIEMPO_S = 1e-9  # evita un tiempo de 0 con relojes de poca resolución


@dataclass
class FilaGeneracion:
    """Una fila de la tabla por generación (la 0 es la población inicial).

    ``mejor_fitness`` es el valor real de la función en el mejor individuo y
    ``fitness_medio`` su media entre los individuos que cumplen todas las
    restricciones (entre todos los evaluables si ninguno las cumple).
    ``evaluaciones`` es el acumulado hasta esa generación.
    """

    generacion: int
    mejor_fitness: float
    fitness_medio: float
    mejor_individuo: dict[str, float]
    evaluaciones: int
    poblacion: int = 0  # tamaño de la población de esa generación


@dataclass
class ResultadoGenetico:
    """Resultado de una corrida; ``mejor_fitness`` es ``nan`` si nada se pudo evaluar."""

    mejor_individuo: dict[str, float]
    mejor_fitness: float
    factible: bool
    generaciones: list[FilaGeneracion]
    poblacion_final: list[dict[str, float]]
    evaluaciones: int
    tiempo_s: float
    semilla: int


@dataclass
class _Individuo:
    genes: list[float]
    fitness: float  # el que maximiza el algoritmo (con la penalización)
    valor: float  # el valor real de la función (nan si no se pudo evaluar)
    violacion: float  # suma de las violaciones (inf si no se pudo evaluar)


class _Modelo:
    """El problema ya compilado: evalúa, repara y genera individuos."""

    def __init__(self, problema: ProblemaOptimizacion | ProblemaPaisaje):
        self.estados: list[float] | None = None  # solo en un paisaje: el x de cada índice
        if isinstance(problema, ProblemaPaisaje):
            self._construir_paisaje(problema)
            return
        self.nombres = list(problema.variables)
        self.funcion = compilar_funcion(problema.funcion, self.nombres)
        self.restricciones = [compilar_restriccion(r, self.nombres) for r in problema.restricciones]
        self.signo = 1.0 if problema.objetivo == "max" else -1.0
        self.enteras = [v.tipo == "entero" for v in problema.variables.values()]
        # Para una variable entera, los límites son los enteros que caben en [min, max].
        self.limites = [
            (float(math.ceil(v.min)), float(math.floor(v.max)))
            if v.tipo == "entero"
            else (float(v.min), float(v.max))
            for v in problema.variables.values()
        ]
        self.sigmas = [FRACCION_SIGMA * (alto - bajo) for bajo, alto in self.limites]

    def _construir_paisaje(self, problema: ProblemaPaisaje) -> None:
        """Un paisaje es una función de un índice entero: ``valores[i]``, sin restricciones."""
        valores = problema.valores
        self.estados = problema.estados
        self.nombres = ["x"]
        self.funcion = lambda entorno: valores[int(entorno["x"])]
        self.restricciones = []
        self.signo = 1.0 if problema.objetivo == "max" else -1.0
        self.enteras = [True]
        self.limites = [(0.0, float(len(valores) - 1))]
        self.sigmas = [FRACCION_SIGMA * (len(valores) - 1)]

    def como_dict(self, individuo: "_Individuo") -> dict[str, float]:
        """El individuo con los nombres de sus variables (en un paisaje, el ``x`` del índice)."""
        if self.estados is not None:
            return {"x": self.estados[int(individuo.genes[0])]}
        return dict(zip(self.nombres, individuo.genes))

    def evaluar(self, genes: list[float]) -> _Individuo:
        entorno = dict(zip(self.nombres, genes))
        try:
            valor = self.funcion(entorno)
            violacion = sum(restriccion(entorno) for restriccion in self.restricciones)
        except _ERRORES_DE_EVALUACION:
            return _Individuo(genes, -math.inf, math.nan, math.inf)
        return _Individuo(genes, self.signo * valor - PENALIZACION * violacion, valor, violacion)

    def reparar(self, genes: list[float]) -> list[float]:
        reparados = []
        for gen, entera, (bajo, alto) in zip(genes, self.enteras, self.limites):
            if entera:
                gen = float(round(gen))
            reparados.append(min(max(gen, bajo), alto))
        return reparados

    def aleatorio(self, rng: random.Random) -> list[float]:
        return [
            float(rng.randint(int(bajo), int(alto))) if entera else rng.uniform(bajo, alto)
            for entera, (bajo, alto) in zip(self.enteras, self.limites)
        ]

    def hijo(
        self, a: _Individuo, b: _Individuo, parametros: ParametrosGA, rng: random.Random
    ) -> list[float]:
        """Cruza (con probabilidad ``prob_cruce``), muta y repara; luego hay que evaluarlo."""
        if rng.random() < parametros.prob_cruce:
            genes = []
            for x, y in zip(a.genes, b.genes):
                bajo, alto = min(x, y), max(x, y)
                holgura = ALFA_BLX * (alto - bajo)
                genes.append(rng.uniform(bajo - holgura, alto + holgura))
        else:
            genes = list(a.genes)
        genes = [
            gen + rng.gauss(0.0, sigma) if rng.random() < parametros.prob_mutacion else gen
            for gen, sigma in zip(genes, self.sigmas)
        ]
        return self.reparar(genes)


def _torneo(poblacion: list[_Individuo], rng: random.Random) -> _Individuo:
    mejor = poblacion[rng.randrange(len(poblacion))]
    for _ in range(TAMANO_TORNEO - 1):
        rival = poblacion[rng.randrange(len(poblacion))]
        if rival.fitness > mejor.fitness:
            mejor = rival
    return mejor


def _fila(
    modelo: _Modelo, generacion: int, poblacion: list[_Individuo], evaluaciones: int
) -> FilaGeneracion:
    mejor = max(poblacion, key=lambda individuo: individuo.fitness)  # el primero en un empate
    valores = [i.valor for i in poblacion if i.violacion == 0.0]
    if not valores:
        valores = [i.valor for i in poblacion if math.isfinite(i.valor)]
    medio = math.fsum(valores) / len(valores) if valores else math.nan
    return FilaGeneracion(generacion, mejor.valor, medio, modelo.como_dict(mejor), evaluaciones, len(poblacion))


def validar_parametros(parametros: ParametrosGA) -> str | None:
    """El primer problema de ``parametros`` escrito como lo diría la corrida, o ``None``.

    Es lo que ``ejecutar_genetico`` lanza como ``ValueError``, pero sin lanzarlo: la pantalla
    lo revisa antes de ejecutar para bloquear el botón con el mismo texto.
    """
    try:
        _validar_parametros(parametros)
    except ValueError as error:
        return str(error)
    return None


def evaluaciones_esperadas(parametros: ParametrosGA) -> int:
    """Cuántas veces evalúa la función una corrida con ``parametros`` (sin correrla).

    Son ``poblacion + generaciones × (poblacion - elitismo)``: los elitistas conservan su
    fitness y no se vuelven a evaluar. Sirve para limitar el trabajo antes de empezar.
    """
    return parametros.poblacion + parametros.generaciones * (parametros.poblacion - parametros.elitismo)


def _validar_parametros(parametros: ParametrosGA) -> None:
    if parametros.poblacion < 2:
        raise ValueError(f"La población debe tener al menos 2 individuos (vale {parametros.poblacion}).")
    if parametros.generaciones < 1:
        raise ValueError(f"Debe haber al menos 1 generación (vale {parametros.generaciones}).")
    if not 0 <= parametros.elitismo < parametros.poblacion:
        raise ValueError(
            f"El elitismo debe estar entre 0 y {parametros.poblacion - 1} (vale {parametros.elitismo})."
        )
    for nombre in ("prob_cruce", "prob_mutacion"):
        if not 0 <= getattr(parametros, nombre) <= 1:
            raise ValueError(
                f"La probabilidad {nombre} debe estar entre 0 y 1 (vale {getattr(parametros, nombre)})."
            )


def ejecutar_genetico(
    problema: ProblemaOptimizacion | ProblemaPaisaje, semilla: int | None = None
) -> ResultadoGenetico:
    """Corre el algoritmo genético sobre una función o un paisaje discreto; ``semilla=None``
    usa ``problema.parametros.semilla``.

    Lanza ``ErrorExpresion`` si la función o una restricción no compilan y
    ``ValueError`` si los parámetros no son válidos: ``cargar_texto`` ya lo
    comprueba, así que con un problema cargado no ocurre. Hay ``generaciones + 1``
    filas y ``poblacion + generaciones × (poblacion - elitismo)`` evaluaciones (los
    elitistas conservan su fitness).
    """
    parametros = problema.parametros
    _validar_parametros(parametros)
    modelo = _Modelo(problema)
    semilla = parametros.semilla if semilla is None else semilla
    rng = random.Random(semilla)
    inicio = time.perf_counter()

    poblacion = [modelo.evaluar(modelo.aleatorio(rng)) for _ in range(parametros.poblacion)]
    evaluaciones = len(poblacion)
    filas = [_fila(modelo, 0, poblacion, evaluaciones)]
    hijos_por_generacion = parametros.poblacion - parametros.elitismo
    for generacion in range(1, parametros.generaciones + 1):
        elite = sorted(poblacion, key=lambda individuo: individuo.fitness, reverse=True)
        nuevos = [
            modelo.evaluar(
                modelo.hijo(_torneo(poblacion, rng), _torneo(poblacion, rng), parametros, rng)
            )
            for _ in range(hijos_por_generacion)
        ]
        poblacion = elite[: parametros.elitismo] + nuevos
        evaluaciones += hijos_por_generacion
        filas.append(_fila(modelo, generacion, poblacion, evaluaciones))

    mejor = max(poblacion, key=lambda individuo: individuo.fitness)
    return ResultadoGenetico(
        mejor_individuo=modelo.como_dict(mejor),
        mejor_fitness=mejor.valor,
        factible=mejor.violacion <= TOLERANCIA_FACTIBLE,
        generaciones=filas,
        poblacion_final=[modelo.como_dict(individuo) for individuo in poblacion],
        evaluaciones=evaluaciones,
        tiempo_s=max(time.perf_counter() - inicio, _MIN_TIEMPO_S),
        semilla=semilla,
    )


def generacion_de_convergencia(resultado: ResultadoGenetico) -> int:
    """Primera generación cuyo mejor fitness está a ``1e-6 × max(1, |final|)`` del final.

    Si el mejor fitness final no es un número (nada se pudo evaluar), es la última.
    """
    filas = resultado.generaciones
    final = filas[-1].mejor_fitness
    if math.isfinite(final):
        tolerancia = TOLERANCIA_CONVERGENCIA * max(1.0, abs(final))
        for fila in filas:
            if abs(fila.mejor_fitness - final) <= tolerancia:
                return fila.generacion
    return filas[-1].generacion


def _resumen(valores: list[float], objetivo: str) -> dict[str, float]:
    """Mejor, peor, media y desviación (poblacional) de los valores finitos."""
    finitos = [valor for valor in valores if math.isfinite(valor)]
    if not finitos:
        return {"mejor": math.nan, "peor": math.nan, "media": math.nan, "desviacion": math.nan}
    media = math.fsum(finitos) / len(finitos)
    desviacion = math.sqrt(math.fsum((v - media) ** 2 for v in finitos) / len(finitos))
    mejor, peor = (max(finitos), min(finitos)) if objetivo == "max" else (min(finitos), max(finitos))
    return {"mejor": mejor, "peor": peor, "media": media, "desviacion": desviacion}


def comparar_corridas(
    problema: ProblemaOptimizacion | ProblemaPaisaje, n: int = 10
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Corre ``n`` veces con las semillas ``semilla, semilla + 1, …`` y las compara.

    Devuelve una fila por corrida (semilla, mejor fitness, generaciones hasta
    converger, evaluaciones y tiempo en milisegundos) y el resumen del mejor
    fitness: mejor y peor según el objetivo (``max`` o ``min``), media y
    desviación estándar poblacional. Las corridas sin valor (``nan``) quedan en la
    tabla pero no entran en el resumen.
    """
    if n < 1:
        raise ValueError(f"El número de corridas debe ser al menos 1 (se pidieron {n}).")
    resultados = [ejecutar_genetico(problema, problema.parametros.semilla + i) for i in range(n)]
    tabla = pd.DataFrame(
        {
            "Semilla": [r.semilla for r in resultados],
            "Mejor fitness": [r.mejor_fitness for r in resultados],
            "Generaciones a converger": [generacion_de_convergencia(r) for r in resultados],
            "Evaluaciones": [r.evaluaciones for r in resultados],
            "Tiempo (ms)": [r.tiempo_s * 1000 for r in resultados],
        }
    )
    return tabla, _resumen([r.mejor_fitness for r in resultados], problema.objetivo)


def texto_de_individuo(individuo: dict[str, float]) -> str:
    """Un individuo escrito como ``x = 8, y = 3`` (el formato de las tablas)."""
    return ", ".join(f"{nombre} = {formatear_numero(valor)}" for nombre, valor in individuo.items())


def _mismo_valor(a: float, b: float) -> bool:
    """Igual, o los dos sin valor (``nan``): dos ``nan`` seguidos no son un cambio."""
    return a == b or (math.isnan(a) and math.isnan(b))


def cambios_del_mejor(resultado: ResultadoGenetico) -> pd.DataFrame:
    """Las generaciones en que cambió el mejor individuo: la secuencia de soluciones que
    el genético fue dejando como mejores (manual §8.3, evidencia 3).

    Siempre trae la generación 0; después, solo las generaciones cuyo mejor fitness difiere
    del de la anterior. Columnas: ``Generación``, ``Mejor fitness`` y ``Mejor individuo``
    (el mismo texto que la tabla por generación).
    """
    filas = []
    anterior = None
    for fila in resultado.generaciones:
        if anterior is None or not _mismo_valor(fila.mejor_fitness, anterior):
            filas.append(fila)
        anterior = fila.mejor_fitness
    return pd.DataFrame(
        {
            "Generación": [fila.generacion for fila in filas],
            "Mejor fitness": [fila.mejor_fitness for fila in filas],
            "Mejor individuo": [texto_de_individuo(fila.mejor_individuo) for fila in filas],
        }
    )


def condicion_de_terminacion_genetico(resultado: ResultadoGenetico) -> str:
    """Por qué terminó la corrida (manual §8.3, evidencia 6), en frases.

    El genético siempre termina por el límite de generaciones; además dice desde qué
    generación el mejor valor dejó de cambiar (convergencia) o que aún cambiaba al final,
    y avisa si el mejor individuo no cumple las restricciones o si nada se pudo evaluar.
    """
    ultima = resultado.generaciones[-1].generacion
    frases = [f"Límite de generaciones ({ultima} completadas)."]
    if not math.isfinite(resultado.mejor_fitness):
        frases.append("Ningún individuo se pudo evaluar: no hay solución.")
        return " ".join(frases)
    convergencia = generacion_de_convergencia(resultado)
    if convergencia < ultima:
        frases.append(
            f"Convergencia: el mejor valor no cambió después de la generación {convergencia}."
        )
    else:
        frases.append(
            "El mejor valor aún cambiaba en la última generación: podría mejorar con más generaciones."
        )
    if not resultado.factible:
        frases.append("El mejor individuo no cumple todas las restricciones.")
    return " ".join(frases)


def tabla_genetico(resultado: ResultadoGenetico) -> pd.DataFrame:
    """La tabla por generación del manual §8.2: una fila por generación (la 0 es la población
    inicial) con el mejor fitness, el fitness promedio, el tamaño de la población, las
    evaluaciones acumuladas y el mejor individuo escrito como ``x = 8, y = 3``.

    Los fitness son números (``nan`` si no se pudo evaluar); el individuo va como texto
    para que Streamlit pueda convertir la tabla sin columnas mezcladas.
    """
    filas = resultado.generaciones
    return pd.DataFrame(
        {
            "Generación": [fila.generacion for fila in filas],
            "Mejor fitness": [fila.mejor_fitness for fila in filas],
            "Fitness promedio": [fila.fitness_medio for fila in filas],
            "Tamaño de población": [fila.poblacion for fila in filas],
            "Evaluaciones acumuladas": [fila.evaluaciones for fila in filas],
            "Mejor individuo": [texto_de_individuo(fila.mejor_individuo) for fila in filas],
        }
    )
