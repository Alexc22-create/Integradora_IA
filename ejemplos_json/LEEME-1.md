# Archivos de ejemplo

Cada archivo `.json` de esta carpeta se puede elegir en la app (barra lateral →
«Archivo a analizar») o subir con «Sube archivos JSON». Los de la primera tabla cubren los
casos de prueba del manual (§10); los demás muestran otros formatos admitidos.

## Casos del manual (§10)

| Caso del manual | Archivo | Qué se espera |
|---|---|---|
| Grafo sin costos, no dirigido | `grafo_lista.json` | Lista de vecinos. BFS, DFS y UCS lo resuelven; UCS trata cada arista como costo 1. |
| Grafo ponderado | `grafo_costos.json` | Costos en cada arista. UCS encuentra el camino más barato, que puede no ser el de menos pasos. |
| Grafo dirigido con ciclo | `grafo_dirigido_ciclo.json` | A → B → C → A forma un ciclo. Ningún algoritmo expande un nodo dos veces ni se queda dando vueltas, y desde E no se puede volver. |
| Laberinto con salida | `laberinto_con_salida.json` | Matriz de 0 (libre) y 1 (pared). Existe una ruta de (0, 0) a (4, 4). |
| Laberinto sin salida | `laberinto_sin_salida.json` | El objetivo está aislado: todos los algoritmos terminan e informan que no hay ruta. |
| Grafo con heurística para un destino | `heuristica_manual.json` | Trae `heuristica` solo para el destino C: Greedy y A* se habilitan únicamente hacia C. |
| Optimización de un paisaje discreto | `optimizacion_paisaje.json` | Un valor por estado del dominio 0..10; Hill Climbing (con reinicios) y el genético buscan el mejor. |
| Optimización de una función | `optimizacion_funcion.json` | Función de dos variables con una restricción y parámetros del genético; los del Hill Climbing se ajustan en la pantalla. |
| Archivo defectuoso o objetivo inexistente | `objetivo_inexistente.json` | El grafo es válido pero declara el objetivo `Z`, que no es un nodo: la app lo avisa y pide elegir uno de la lista; no ejecuta nada a ciegas. Los defectuosos están en la tabla de abajo. |

## JSON inválidos (la app debe explicar qué corregir, sin romperse)

| Archivo | Problema | Qué dice la app |
|---|---|---|
| `invalido_sintaxis.json` | Llave y corchetes sin cerrar | Línea y columna del error de sintaxis. |
| `invalido_nodo_inexistente.json` | `B` apunta a `Z`, que no existe como nodo | Qué nodo falta y cómo agregarlo. |
| `invalido_laberinto_irregular.json` | Las filas del laberinto no miden lo mismo | Qué fila difiere y cuántas celdas tiene cada una. |
| `invalido_costo_texto.json` | El costo de A → B es `"caro"` | Que el costo debe ser un número. |
| `invalido_paisaje_longitud.json` | El dominio tiene 5 estados pero hay 3 valores | Cuántos estados y cuántos valores hay. |

## Otros formatos

| Archivo | Para qué sirve |
|---|---|
| `arbol_dirigido.json` | Un árbol como grafo dirigido (la raíz es el primer nodo). |
| `grafo_costos_notas.json` | Otro grafo ponderado de 8 nodos, con costos distintos de `grafo_costos.json`. |
| `grafo_extendido.json` | Formato extendido (`"tipo": "grafo"`) con costos, heurística, posiciones, inicio y objetivo. |
| `laberinto_clase.json` | Laberinto de 10 × 12 con inicio y objetivo. |
| `laberinto_notas.json` | Laberinto de 4 × 4 sin inicio ni objetivo: la app propone las esquinas (superior izquierda e inferior derecha) y se pueden cambiar. |
| `optimizacion_meseta.json` | Paisaje con una meseta y un óptimo local: el Hill Climbing sin reinicios se queda en 6; con laterales y reinicios llega al máximo 14. |
| `laberinto_8_movimientos.json` | Laberinto con movimientos en 8 direcciones y costo diagonal propio. |
