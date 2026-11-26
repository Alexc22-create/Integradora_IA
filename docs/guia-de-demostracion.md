# Guía de la demostración en vivo

Para ensayar y para el día de la entrega. Todo se hace con la app abierta
(`./run.sh` → <http://localhost:8501>).

## Antes de empezar (2 minutos)

- [ ] `./run.sh` abre la app sin errores; la barra lateral lista los ejemplos.
- [ ] Tienes a mano los archivos que dé el profesor y la carpeta `ejemplos_json/`.
- [ ] Recargas la página (F5) y pulsas **Reiniciar** si quedó algo de un ensayo.

## Recorrido sugerido (≈ 10 minutos)

Cada fila: elige el archivo en «Archivo a analizar» (barra lateral), elige inicio y objetivo si hace falta, deja
los algoritmos recomendados (o marca todos) y pulsa **Ejecutar**.

| # | Archivo | Qué mostrar | Qué debe verse |
|---|---|---|---|
| 1 | `grafo_lista.json` | Grafo no dirigido, sin costos | La app detecta «sin costos»; BFS, DFS y UCS lo resuelven; UCS usa costo 1 por arista |
| 2 | `grafo_costos.json` | UCS contra BFS | El camino más barato no es el de menos pasos: el costo acumulado difiere de la longitud |
| 3 | `grafo_dirigido_ciclo.json` | Dirección y ciclo | Respeta las flechas; ningún nodo se expande dos veces; de `E` no se puede volver a `A` |
| 4 | `laberinto_con_salida.json` | Ruta en el laberinto | Celdas expandidas numeradas y la ruta en rojo |
| 5 | `laberinto_sin_salida.json` | Sin solución | Título **Sin camino** en rojo y «No existe ruta del inicio al objetivo» |
| 6 | `heuristica_manual.json` | Greedy y A* | Solo se ofrecen hacia `C`, el objetivo para el que se declaró `h(n)` |
| 7 | `optimizacion_paisaje.json` | Hill Climbing y genético sobre un paisaje | Trayectoria del HC y paisaje con el mejor estado, tablas, 10 corridas comparadas |
| 8 | `optimizacion_funcion.json` | Hill Climbing y genético sobre una función | Parámetros editables, restricción respetada, conclusión de cinco partes |
| 9 | `objetivo_inexistente.json` | Objetivo que no es un nodo | Aviso «el nodo objetivo … no existe en el grafo; elige uno de la lista»; no ejecuta nada a ciegas |
| 10 | `invalido_sintaxis.json` y los demás `invalido_*.json` | Archivo defectuoso | Un error en español que dice qué corregir (línea y columna, nodo, fila o valor) |

**Vista previa:** al elegir un grafo o laberinto se dibuja solo, antes de ejecutar; si el dibujo no
sale, la app lo avisa y sigue funcionando.

**Paso a paso** (en cualquiera de las filas 1–6): bajo la gráfica de un algoritmo, enciende
*Ver paso a paso* y mueve el slider. Morado = nodo actual, amarillo = frontera, verde =
explorado. Apágalo para volver al resultado completo con la ruta.

## Con el archivo que traiga el profesor

1. Súbelo con «Sube archivos JSON» (barra lateral) y elígelo en «Archivo a analizar».
2. Lee el resumen y las incidencias: ahí aparece cualquier advertencia (nodos numéricos
   convertidos a texto, costos negativos, heurística ignorada).
3. Responde las dos preguntas; la recomendación muestra qué reglas se activaron (`R01`, …).
4. Si el archivo no declara inicio, objetivo o dirección, la app los pregunta.
5. Mira la pestaña **Comparación**: tabla, gráficas y conclusión de cinco partes.

## Preguntas probables y respuesta corta

| Pregunta | Respuesta |
|---|---|
| ¿Por qué recomendó UCS y no BFS? | Porque el grafo tiene costos y se priorizó el menor costo (regla en el panel de reglas). BFS minimiza pasos, no costo. |
| ¿Qué es la frontera? | Los nodos descubiertos que aún no se expanden; en la tabla son las columnas *Frontera antes* y *Frontera después* y en el paso a paso, lo amarillo. |
| ¿Cómo se desempata en A*? | Menor `f`; a igual `f`, menor `h`; a igual `h`, el nombre del nodo. |
| ¿Dónde están las reglas IF–THEN? | `integradora/experto/reglas.py`; se exportan con `python -m integradora.experto.exportar reglas.md`. |
| ¿Qué pasa con un ciclo? | Cada algoritmo guarda lo ya visitado (o el mejor costo) y no vuelve a expandirlo. |
| ¿Cómo se valida un archivo? | `integradora/datos/cargador.py` y `validador.py`; nunca lanza una excepción: devuelve incidencias con qué corregir. |
| ¿Se puede repetir una corrida del genético? | Sí: la semilla es un parámetro; con la misma semilla sale el mismo resultado. |

## Si algo falla en vivo

| Síntoma | Qué hacer |
|---|---|
| La página queda en blanco o rara | F5; si sigue, **Reiniciar** en la barra lateral |
| Un archivo no carga | Léelo en voz alta: el mensaje dice qué corregir. Corrige y vuelve a subirlo |
| Una gráfica falla | Esa evidencia muestra «No se pudo dibujar…» y las demás siguen; sigue con la tabla |
| La app no arranca | `./run.sh` en una terminal nueva; revisa que sea Python 3.10 o más nuevo |

## Para ensayar con archivos hostiles

En `tests/hostiles/` hay archivos pensados para romper la app (vacío, `null`, lista en la
raíz, `NaN`, laberinto irregular, costos de texto, nodos numéricos). Todos deben terminar en
un mensaje claro, nunca en un traceback. Los grandes (2000 nodos, laberinto de 60 × 60,
paisaje de 100 000 puntos) los genera `tests/test_hostiles.py`.

## Riesgo conocido: Hill Climbing

Hill Climbing ya está integrado (paisaje discreto y funciones), con laterales, reinicios,
máximo/mínimo y las columnas de traza del manual. Dos límites para decirlos con franqueza:

- no se implementó Hill Climbing sobre grafos: el manual lo pide en §10 como «grafo para HC»
  y su «evaluación local del movimiento» es ambigua; conviene confirmar con el profesor qué espera;
- con la semilla fija el resultado se repite, pero un HC sin reinicios puede quedarse en un
  óptimo local: es lo que muestra `optimizacion_meseta.json`.
