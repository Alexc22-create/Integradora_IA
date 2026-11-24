"""Vuelca la base de conocimientos del sistema experto a un documento Markdown.

El equipo lo usa para el informe técnico. Desde la terminal:

    python -m integradora.experto.exportar            # imprime el documento
    python -m integradora.experto.exportar base.md    # lo guarda en base.md (UTF-8)

La condición y la razón de cada regla son sus textos; la conclusión la genera
``reglas.describir_efecto``, la misma función que escribe la traza del motor. Después de las
reglas va el catálogo de experimentos que propone ``experimentos.proponer_experimento``.
"""
import sys
from pathlib import Path

from integradora.experto.experimentos import CATALOGO_EXPERIMENTOS, Experimento
from integradora.experto.reglas import REGLAS, describir_efecto

_USO = "Uso: python -m integradora.experto.exportar [ruta.md]"

# Por qué no se pudo escribir, según el tipo de error del sistema (para no mostrar su
# mensaje en inglés).
_MOTIVOS = (
    (FileNotFoundError, "la carpeta no existe"),
    (PermissionError, "no hay permiso para escribir ahí"),
    (IsADirectoryError, "esa ruta es una carpeta"),
    (NotADirectoryError, "una parte de la ruta no es una carpeta"),
)


def _celda(texto: str) -> str:
    """Texto seguro para una celda: sin saltos de línea y con las barras verticales escapadas."""
    return " ".join(texto.split()).replace("|", "\\|")


def _seccion_de_experimento(experimento: Experimento) -> list[str]:
    """Las líneas Markdown de un experimento del catálogo."""
    contra = ", ".join(experimento.contrastes) or "ninguno (se repite el mismo algoritmo)"
    return [
        f"### **{experimento.id}** — {experimento.titulo}",
        "",
        f"- **Pregunta**: {experimento.pregunta}",
        f"- **Hipótesis**: {experimento.hipotesis}",
        f"- **Algoritmo principal**: {experimento.principal}; **se contrasta con**: {contra}",
        f"- **Métricas**: {'; '.join(experimento.metricas)}",
        f"- **Condiciones**: {'; '.join(experimento.condiciones)}",
        "",
    ]


def _seccion_de_experimentos() -> list[str]:
    return [
        "## Experimentos",
        "",
        "Además de recomendar, el sistema propone qué comparar antes de ejecutar: una "
        "pregunta, una hipótesis escrita de antemano con lo que se sabe del problema, el "
        "algoritmo principal y contra quién se contrasta (siempre algoritmos compatibles). "
        "Si un algoritmo queda fuera, explica por qué y qué datos habría que añadir al "
        "archivo para poder compararlo. La hipótesis de cada experimento se ajusta al "
        "problema cargado; aquí va la general.",
        "",
        *(linea for e in CATALOGO_EXPERIMENTOS for linea in _seccion_de_experimento(e)),
    ]


def exportar_base_conocimientos() -> str:
    """El documento Markdown con una tabla de todas las reglas, en el orden de ``REGLAS``,
    seguida del catálogo de experimentos."""
    filas = [
        "| "
        + " | ".join(
            _celda(texto)
            for texto in (
                regla.id,
                regla.fase,
                regla.descripcion,
                describir_efecto(regla.efecto),
                regla.razon,
            )
        )
        + " |"
        for regla in REGLAS
    ]
    lineas = [
        "# Base de conocimientos del sistema experto",
        "",
        "Reglas SI-ENTONCES con las que el sistema experto decide qué algoritmos recomendar "
        "para el problema cargado. Cada regla tiene un id, una fase, una condición (SI), "
        "una conclusión (ENTONCES) y la razón que se le muestra al usuario.",
        "",
        "- **Derivar**: se aplican hasta que ninguna aporte hechos nuevos; solo deducen "
        "hechos (por ejemplo, que un problema sin costos tiene costo uniforme).",
        "- **Concluir**: se evalúan una sola vez con los hechos ya derivados y deciden qué "
        "algoritmos son compatibles, excluidos, recomendados o llevan advertencia; un "
        "algoritmo excluido nunca se recomienda.",
        "",
        "| Id | Fase | Condición | Conclusión | Razón |",
        "|---|---|---|---|---|",
        *filas,
        "",
        *_seccion_de_experimentos(),
    ]
    return "\n".join(lineas)


def main(argv: list[str] | None = None) -> int:
    """Guarda el documento en la ruta dada o, sin ruta, lo imprime. Devuelve el código de salida."""
    argumentos = sys.argv[1:] if argv is None else argv
    if argumentos in (["-h"], ["--help"]):
        print(_USO)
        return 0
    if len(argumentos) > 1:
        print(_USO, file=sys.stderr)
        return 2
    documento = exportar_base_conocimientos()
    if not argumentos:
        if hasattr(sys.stdout, "reconfigure"):
            # Sin esto, una terminal o una redirección que no sea UTF-8 falla con "≥".
            sys.stdout.reconfigure(encoding="utf-8")
        print(documento, end="")
        return 0
    ruta = Path(argumentos[0])
    try:
        ruta.write_text(documento, encoding="utf-8")
    except OSError as error:
        motivo = next(
            (texto for tipo, texto in _MOTIVOS if isinstance(error, tipo)),
            "el sistema no permitió escribir el archivo",
        )
        print(f"No se pudo escribir {ruta}: {motivo}.", file=sys.stderr)
        return 1
    print(f"Base de conocimientos guardada en {ruta} ({len(REGLAS)} reglas).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
