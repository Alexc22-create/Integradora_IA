"""Archivos hostiles: lo que un profesor (o un compañero) podría subir sin querer o queriendo.

Ninguno debe lanzar una excepción ni dejar la pantalla en blanco: o se carga con su
advertencia, o se rechaza con un mensaje en español que diga qué corregir. Los pequeños
están en ``tests/hostiles/`` (también sirven para ensayar a mano); los grandes se generan
aquí para no guardar megabytes en el repositorio. "Rápido" son segundos, no minutos: los
límites son holgados a propósito, para detectar un algoritmo cuadrático, no un ruido.
"""
import json
import time
from pathlib import Path

import pytest

from integradora.datos.cargador import cargar_archivo
from integradora.datos.modelos import ProblemaGrafo, ProblemaLaberinto, ProblemaPaisaje
from tests.test_app import (
    OPT,
    elegir_archivo,
    elegir_nodos,
    elegir_todos,
    ejecutar,
    errores_de,
    nueva_app,
)

CARPETA = Path(__file__).resolve().parent / "hostiles"

# Archivo → fragmento del mensaje de error; ``None`` si debe cargar (con advertencia).
ESPERADO = {
    "vacio.json": "vacío",
    "null.json": "raíz",
    "lista_en_la_raiz.json": "raíz",
    "nan_en_costo.json": "no finito",
    "laberinto_irregular.json": "misma longitud",
    "costos_texto.json": "no es un número finito",
    "nodos_numericos.json": None,
}


def cargar(nombre: str, contenido: bytes):
    return cargar_archivo(nombre, contenido)


def test_cada_archivo_hostil_pequeno_esta_en_la_tabla_de_esperados():
    assert sorted(ruta.name for ruta in CARPETA.glob("*.json")) == sorted(ESPERADO)


@pytest.mark.parametrize("nombre", sorted(ESPERADO))
def test_los_hostiles_pequenos_se_rechazan_o_se_cargan_con_aviso(nombre):
    carga = cargar(nombre, (CARPETA / nombre).read_bytes())
    esperado = ESPERADO[nombre]
    if esperado is None:
        assert carga.ok and carga.problema is not None
        assert any(i.severidad == "advertencia" for i in carga.incidencias)
        return
    assert carga.ok is False and carga.problema is None
    errores = [i for i in carga.incidencias if i.severidad == "error"]
    assert errores and any(esperado in i.mensaje for i in errores), [i.mensaje for i in errores]
    for error in errores:
        assert "Traceback" not in error.mensaje and (error.sugerencia or "corrig" in error.mensaje.lower())


@pytest.mark.parametrize("nombre", sorted(ESPERADO))
def test_los_hostiles_pequenos_no_rompen_la_app(nombre):
    carga = cargar(nombre, (CARPETA / nombre).read_bytes())
    at = nueva_app({nombre: carga})
    elegir_archivo(at, nombre)
    assert not at.exception
    if ESPERADO[nombre] is not None:
        assert errores_de(at) and len(at.tabs) == 0 and len(at.dataframe) == 0


def test_json_anidado_a_demasiada_profundidad_se_rechaza_con_mensaje():
    carga = cargar("anidado.json", b"[" * 200_000 + b"]" * 200_000)
    assert carga.ok is False
    assert any("profundidad" in i.mensaje for i in carga.incidencias)


# --- grandes -----------------------------------------------------------------


def _bytes(datos: object) -> bytes:
    return json.dumps(datos).encode("utf-8")


def _cadena(n: int) -> bytes:
    return _bytes({f"n{i}": ([f"n{i + 1}"] if i < n - 1 else []) for i in range(n)})


def _laberinto(lado: int, con_salida: bool) -> bytes:
    matriz = [[0] * lado for _ in range(lado)]
    if not con_salida:  # un muro completo entre el inicio y el objetivo
        for columna in range(lado):
            matriz[lado // 2][columna] = 1
    return _bytes({"laberinto": matriz, "inicio": [0, 0], "objetivo": [lado - 1, lado - 1]})


def _paisaje(puntos: int) -> bytes:
    return _bytes(
        {
            "tipo": "optimizacion",
            "problema": "paisaje_discreto",
            "dominio": {"min": 0, "max": puntos - 1, "paso": 1},
            "valores_objetivo": [(i * 7919) % 1000 for i in range(puntos)],
        }
    )


def _cronometrado(funcion, limite_s: float, que: str):
    inicio = time.perf_counter()
    valor = funcion()
    transcurrido = time.perf_counter() - inicio
    assert transcurrido < limite_s, f"{que} tardó {transcurrido:.1f} s (límite {limite_s} s)"
    return valor


def test_cadena_de_2000_nodos_carga_y_se_busca_de_punta_a_punta():
    carga = _cronometrado(lambda: cargar("cadena.json", _cadena(2000)), 3.0, "cargar la cadena")
    assert carga.ok and isinstance(carga.problema, ProblemaGrafo)
    at = nueva_app({"cadena.json": carga})
    elegir_archivo(at, "cadena.json")
    elegir_nodos(at, "cadena.json", "n0", "n1999")
    elegir_todos(at, "cadena.json")
    _cronometrado(lambda: ejecutar(at), 60.0, "ejecutar BFS/DFS/UCS en 2000 nodos")
    assert not at.exception and not errores_de(at)
    resultados = at.session_state["ultima_ejecucion"]["resultados"]
    assert all(res is not None and res.encontrada for res in resultados.values())
    assert len(at.get("image")) >= len(resultados)


def test_cadena_de_2000_nodos_admite_el_paso_a_paso_hasta_el_final():
    carga = cargar("cadena.json", _cadena(2000))
    at = nueva_app({"cadena.json": carga})
    elegir_archivo(at, "cadena.json")
    elegir_nodos(at, "cadena.json", "n0", "n1999")
    elegir_solo_bfs = at.multiselect(key="algoritmos::cadena.json").set_value(["BFS"])
    elegir_solo_bfs.run()
    ejecutar(at)
    at.toggle(key="ver_paso::cadena.json::BFS").set_value(True).run()
    slider = at.slider(key="paso::cadena.json::BFS")
    assert slider.max == 1999
    _cronometrado(lambda: slider.set_value(1999).run(), 30.0, "dibujar el último paso")
    assert not at.exception


@pytest.mark.parametrize("con_salida", [True, False])
def test_laberinto_de_60_por_60_con_y_sin_salida(con_salida):
    carga = _cronometrado(
        lambda: cargar("laberinto.json", _laberinto(60, con_salida)), 3.0, "cargar el laberinto"
    )
    assert carga.ok and isinstance(carga.problema, ProblemaLaberinto)
    at = nueva_app({"laberinto.json": carga})
    elegir_archivo(at, "laberinto.json")
    elegir_todos(at, "laberinto.json")
    _cronometrado(lambda: ejecutar(at), 60.0, "ejecutar en un laberinto de 3600 celdas")
    assert not at.exception and not errores_de(at)
    resultados = at.session_state["ultima_ejecucion"]["resultados"]
    assert resultados and all(res is not None and res.encontrada is con_salida for res in resultados.values())


def test_paisaje_de_100000_puntos_se_carga_y_el_genetico_termina():
    carga = _cronometrado(lambda: cargar("paisaje.json", _paisaje(100_000)), 5.0, "cargar el paisaje")
    assert carga.ok and isinstance(carga.problema, ProblemaPaisaje) and carga.problema.n == 100_000
    at = nueva_app({"paisaje.json": carga})
    elegir_archivo(at, "paisaje.json")
    assert not at.exception
    _cronometrado(lambda: ejecutar(at), 60.0, "ejecutar el genético en 100 000 puntos")
    assert not at.exception and not errores_de(at)
    assert at.session_state["ultima_ejecucion"]["optimizacion"] is not None
