"""La documentación de entrega: README, run.sh, guía de la demostración y carpeta de evidencias."""
import os
import re
import subprocess
from pathlib import Path

import pytest

from integradora.datos.cargador import cargar_texto, listar_ejemplos
from integradora.datos.modelos import (
    ProblemaGrafo,
    ProblemaLaberinto,
    ProblemaOptimizacion,
    ProblemaPaisaje,
)

RAIZ = Path(__file__).resolve().parents[1]
README = RAIZ / "README.md"
GUIA = RAIZ / "docs" / "guia-de-demostracion.md"


def _bloques_json(texto: str) -> list[str]:
    return re.findall(r"```json\n(.*?)```", texto, flags=re.DOTALL)


def test_run_sh_existe_es_ejecutable_y_tiene_sintaxis_valida():
    script = RAIZ / "run.sh"
    assert script.is_file() and os.access(script, os.X_OK)
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0
    contenido = script.read_text(encoding="utf-8")
    assert contenido.startswith("#!/usr/bin/env bash")
    assert "set -e" in contenido
    for fragmento in ("python3 -m venv", "streamlit run app.py"):
        assert fragmento in contenido, fragmento
    assert re.search(r"pip install .*-r requirements\.txt", contenido)


def test_run_sh_evita_el_correo_de_bienvenida_de_streamlit():
    contenido = (RAIZ / "run.sh").read_text(encoding="utf-8")
    assert "credentials.toml" in contenido and 'email = ""' in contenido
    assert "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false" in contenido


def test_run_sh_se_puede_llamar_desde_otra_carpeta():
    contenido = (RAIZ / "run.sh").read_text(encoding="utf-8")
    assert 'cd "$(dirname "$0")"' in contenido


def test_la_carpeta_evidencias_existe_para_el_zip():
    assert (RAIZ / "evidencias" / ".gitkeep").is_file()


def test_el_readme_dice_como_instalar_y_ejecutar_en_los_tres_entornos():
    texto = README.read_text(encoding="utf-8")
    for fragmento in (
        "Linux Mint",
        "Google Colab",
        "VS Code",
        "pip install -r requirements.txt",
        "streamlit run app.py",
        "./run.sh",
        "python -m pytest",
    ):
        assert fragmento in texto, fragmento


def test_el_readme_explica_el_zip_la_arquitectura_y_las_reglas_exportadas():
    texto = README.read_text(encoding="utf-8")
    for fragmento in (
        "Proyecto_EquipoXX/",
        "ejemplos_json/",
        "evidencias/",
        "python -m integradora.experto.exportar",
        "R01",
    ):
        assert fragmento in texto, fragmento
    paquetes = [p.name for p in (RAIZ / "integradora").iterdir() if p.is_dir() and p.name != "__pycache__"]
    assert paquetes
    for paquete in paquetes:
        assert f"integradora/{paquete}" in texto, paquete


def test_el_readme_trae_un_ejemplo_valido_de_cada_formato():
    bloques = _bloques_json(README.read_text(encoding="utf-8"))
    tipos = set()
    for bloque in bloques:
        carga = cargar_texto(bloque)
        assert carga.ok, (bloque, [i.mensaje for i in carga.incidencias])
        tipos.add(type(carga.problema))
    assert tipos == {ProblemaGrafo, ProblemaLaberinto, ProblemaOptimizacion, ProblemaPaisaje}
    assert len(bloques) >= 5  # lista, costos, extendido con heurística, laberinto, función, paisaje


def test_el_readme_documenta_las_convenciones_que_sorprenden():
    texto = README.read_text(encoding="utf-8").lower()
    assert "diagonal" in texto and "esquina" in texto  # 8 movimientos cruzan esquinas de paredes
    assert "desempate" in texto and "a*" in texto  # f, luego h, luego el nombre


def test_el_readme_dice_que_la_optimizacion_usa_hill_climbing_y_el_genetico():
    texto = README.read_text(encoding="utf-8")
    assert "algoritmo genético" in texto and "Hill Climbing" in texto
    assert "no está\nimplementado" not in texto and "reinicios" in texto


def test_la_guia_nombra_solo_ejemplos_que_existen_y_cubre_los_del_manual():
    texto = GUIA.read_text(encoding="utf-8")
    nombrados = set(re.findall(r"`([A-Za-z0-9_]+\.json)`", texto))
    assert nombrados <= set(listar_ejemplos()) | {p.name for p in (RAIZ / "tests" / "hostiles").glob("*.json")}
    for archivo in (
        "grafo_lista.json", "grafo_costos.json", "grafo_dirigido_ciclo.json",
        "laberinto_con_salida.json", "laberinto_sin_salida.json", "heuristica_manual.json",
        "optimizacion_paisaje.json", "optimizacion_funcion.json", "objetivo_inexistente.json",
    ):
        assert archivo in nombrados, archivo
    assert any(n.startswith("invalido_") for n in nombrados)


def test_la_guia_advierte_del_riesgo_de_hill_climbing():
    texto = GUIA.read_text(encoding="utf-8")
    assert "Hill Climbing" in texto and "riesgo" in texto.lower()


# ---------------------------------------------------------------------------
# Lo que dice la documentación coincide con lo que hace el programa
# ---------------------------------------------------------------------------

LEEME = RAIZ / "ejemplos_json" / "LEEME.md"


def test_el_readme_dice_el_orden_real_de_los_vecinos():
    """Los vecinos se visitan en el orden del archivo; el nombre solo desempata (UCS, Greedy, A*)."""
    from integradora.busqueda import ALGORITMOS
    from integradora.busqueda.espacio import crear_espacio

    problema = cargar_texto('{"grafo": {"A": ["C", "B"], "B": ["D"], "C": ["D"], "D": []}}').problema
    resultado = ALGORITMOS["BFS"].funcion(crear_espacio(problema), "A", "D", registrar=True)
    assert [paso.actual for paso in resultado.pasos] == ["A", "C", "B", "D"]  # no alfabético

    (vecinos,) = re.findall(r"\*\*Orden de los vecinos\.\*\*(.*?)\n- \*\*", README.read_text(encoding="utf-8"), flags=re.DOTALL)
    assert "alfabétic" not in vecinos
    assert "orden del archivo" in vecinos and "desempat" in vecinos


def test_la_guia_nombra_las_columnas_reales_de_la_frontera():
    from integradora.busqueda import ALGORITMOS
    from integradora.busqueda.espacio import crear_espacio
    from integradora.busqueda.resultado import pasos_a_dataframe

    problema = cargar_texto('{"grafo": {"A": ["B"], "B": []}}').problema
    espacio = crear_espacio(problema)
    resultado = ALGORITMOS["BFS"].funcion(espacio, "A", "B", registrar=True)
    columnas = pasos_a_dataframe(resultado, espacio)[0].columns.tolist()

    (fila,) = [l for l in GUIA.read_text(encoding="utf-8").splitlines() if "¿Qué es la frontera?" in l]
    citadas = re.findall(r"\*([^*]+)\*", fila)
    assert citadas and all(nombre in columnas for nombre in citadas), (citadas, columnas)


def test_el_leeme_describe_el_laberinto_sin_extremos_como_lo_trata_la_app():
    (fila,) = [l for l in LEEME.read_text(encoding="utf-8").splitlines() if "laberinto_notas.json" in l]
    assert "la app los pregunta" not in fila
    assert "esquina" in fila


def test_run_sh_avisa_que_instalar_tarda_y_se_recupera_de_un_venv_a_medias():
    """Sin aviso, el ``pip install -q`` de la primera vez parece colgado y se cancela con Ctrl+C."""
    contenido = (RAIZ / "run.sh").read_text(encoding="utf-8")
    instalar = contenido.index("pip install")
    aviso = contenido.rfind("echo", 0, instalar)
    assert aviso != -1 and "tarda" in contenido[aviso:instalar]
    # un .venv sin activate (creación interrumpida) se vuelve a crear en vez de fallar siempre
    assert ".venv/bin/activate" in contenido.split("pip install")[0].split("python3 -m venv")[0]
