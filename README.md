# Laboratorio de búsqueda y optimización

Proyecto integrador de **Fundamentos de Inteligencia Artificial**. Una app de Streamlit que
carga un archivo `.json` (grafo, árbol, laberinto, función o paisaje de optimización), lo
valida, hace dos preguntas, recomienda algoritmos con un sistema experto de reglas IF–THEN,
los ejecuta mostrando su tabla de iteraciones y los compara.

| Si el archivo es… | Algoritmos | Evidencias por algoritmo |
|---|---|---|
| Grafo, árbol o laberinto | BFS, DFS, UCS, Greedy, A* | gráfica, tabla de iteraciones, orden de búsqueda, ruta, resumen y condición de terminación; luego una comparación con conclusión |
| Función o paisaje discreto | Hill Climbing y algoritmo genético | gráfica, tabla de iteraciones o generaciones, secuencia de mejores soluciones, mejor solución, resumen y condición de terminación; luego N corridas de ambos comparadas |

## Inicio rápido

### Linux Mint (o cualquier Linux con Python 3.10 o más nuevo)

```bash
cd integradora_ia
./run.sh
```

`run.sh` crea el entorno `.venv` la primera vez, instala `requirements.txt` y abre
<http://localhost:8501>. Lo mismo, paso a paso:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### VS Code

1. Abre la carpeta del proyecto (`Archivo → Abrir carpeta`).
2. `Ctrl+Shift+P` → *Python: Select Interpreter* → elige el de `.venv` (créalo con los
   comandos de arriba si no existe).
3. En la terminal integrada: `pip install -r requirements.txt` y `streamlit run app.py`.

### Google Colab

Sube el ZIP (o la carpeta) a Colab y, en una celda cada línea:

```python
!unzip -q Proyecto_EquipoXX.zip && cd Proyecto_EquipoXX
%cd Proyecto_EquipoXX
!pip install -q -r requirements.txt
!streamlit run app.py &>/content/log.txt &
!npx --yes localtunnel --port 8501
```

Abre el enlace `https://….loca.lt`; si pide una contraseña, es la IP pública de la máquina
(`!curl -s ipv4.icanhazip.com`). El motor (`integradora/`) también se puede usar sin la
interfaz desde un cuaderno: `from integradora.busqueda import ALGORITMOS`.

## Formatos de archivo

Un ejemplo de cada tipo; los archivos completos y qué caso del manual cubre cada uno están
en [`ejemplos_json/LEEME.md`](ejemplos_json/LEEME.md). La app acepta `.json`, `.jason` y `.txt`.

**Grafo o árbol, lista de vecinos** (sin costos; cada arista cuesta 1):

```json
{"A": ["B", "C"], "B": ["A", "D"], "C": ["A"], "D": ["B"]}
```

**Grafo con costos:**

```json
{"A": {"B": 2, "C": 5}, "B": {"A": 2}, "C": {"A": 5}}
```

**Formato extendido** (dirección, heurística para un objetivo, inicio y objetivo):

```json
{
  "tipo": "grafo",
  "dirigido": false,
  "grafo": {"A": {"B": 2, "C": 5}, "B": {"A": 2, "C": 1}, "C": {"A": 5, "B": 1}},
  "heuristica": {"objetivo": "C", "valores": {"A": 3, "B": 1, "C": 0}},
  "inicio": "A",
  "objetivo": "C"
}
```

Con `"dirigido": false` basta escribir cada arista una vez: la inversa se agrega con el mismo
costo (si ya estaba escrita con otro costo, se conserva y se avisa). Sin el campo, la app
pregunta la dirección.

**Laberinto** (`0` libre, `1` pared; `[fila, columna]`; `movimientos` 4 u 8 es opcional):

```json
{
  "laberinto": [[0, 0, 1], [1, 0, 1], [0, 0, 0]],
  "inicio": [0, 0],
  "objetivo": [2, 2],
  "movimientos": 4
}
```

**Función de optimización** (`max` o `min`; restricciones y parámetros del genético opcionales; el Hill Climbing se configura en la pantalla):

```json
{
  "tipo": "optimizacion",
  "objetivo": "max",
  "funcion_objetivo": "-(x - 3)**2 - (y + 1)**2 + 10",
  "variables": {"x": {"min": -10, "max": 10}, "y": [-10, 10]},
  "restricciones": ["x + y <= 4"],
  "parametros": {"poblacion": 60, "generaciones": 120, "prob_cruce": 0.8,
                 "prob_mutacion": 0.1, "elitismo": 2, "semilla": 42}
}
```

**Paisaje discreto** (un valor por estado del dominio):

```json
{
  "tipo": "optimizacion",
  "problema": "paisaje_discreto",
  "dominio": {"min": 0, "max": 4, "paso": 1},
  "valores_objetivo": [1, 3, 7, 4, 6]
}
```

Un archivo defectuoso no rompe la app: se muestra qué dato corregir (línea y columna si es
un error de sintaxis, el nodo o la celda si es de contenido).

## Arquitectura

```
app.py                      pantalla de Streamlit; solo orquesta
integradora/datos           cargador y validador de JSON, modelos de problema
integradora/busqueda        espacio (grafo o laberinto) y los cinco algoritmos
integradora/optimizacion    expresiones seguras, Hill Climbing y algoritmo genético
integradora/experto         hechos, reglas IF–THEN, motor, experimentos y exportación
integradora/comparativa     tabla comparativa y conclusión automática
integradora/visual          gráficas (grafo, laberinto, paso a paso, optimización)
ejemplos_json/              casos del manual, JSON inválidos y LEEME.md
tests/                      pruebas, incluidas las de archivos hostiles (tests/hostiles/)
evidencias/                 capturas y salidas para el reporte
docs/                       guía de la demostración
```

Cada módulo se puede probar sin la interfaz. Las gráficas se crean sin `pyplot`, y todo
texto del usuario (nombres de nodos, de archivos) se escapa antes de mostrarse.

## Reglas del sistema experto

El sistema experto deduce hechos del archivo (tipo, dirección, costos, heurística, tamaño),
hace dos preguntas (qué quieres resolver y qué priorizas) y aplica reglas IF–THEN
(`R01`, `R02`, …) que recomiendan, descartan o advierten. En la pantalla, cada recomendación
muestra las reglas que se activaron. La base completa se exporta como una tabla Markdown:

```bash
python -m integradora.experto.exportar reglas.md   # sin argumento, la imprime
```

## Convenciones que conviene conocer

- **Orden de los vecinos.** En un grafo, el orden del archivo (con `{"A": ["C", "B"]}`, BFS
  expande primero C y luego B); el nombre del nodo solo desempata en UCS, Greedy y A\*.
  En un laberinto, arriba, abajo, izquierda, derecha y, con 8 movimientos, las cuatro
  diagonales.
- **Diagonales.** Con 8 movimientos se permite cruzar entre dos paredes que se tocan por la
  esquina; la interfaz lo avisa junto al selector.
- **Desempate en A\*.** Sale primero la menor `f = g + h`; a igual `f`, la menor `h` (la más
  cercana al objetivo); a igual `h`, el nombre. Así A* ayuda en un laberinto abierto, donde
  todas las celdas tienen la misma `f`.
- **Heurística.** Un archivo declara `h(n)` para un solo objetivo; Greedy y A* solo se ofrecen
  hacia ese objetivo.
- **Vista previa.** Al elegir un grafo, un árbol o un laberinto, la app lo dibuja enseguida, antes
  de ejecutar nada, y marca el inicio y el objetivo conforme los eliges.
- **Paso a paso.** Bajo cada gráfica de búsqueda, el interruptor *Ver paso a paso* muestra el
  estado después de cada iteración: nodo actual (morado), frontera (amarillo) y explorado
  (verde).

## Alcance de la optimización

La optimización (función o paisaje discreto) se resuelve con dos algoritmos que se
comparan:

- **Hill Climbing** de ascenso por la pendiente más pronunciada, con movimientos laterales
  limitados (`max_laterales`), reinicios aleatorios (`reinicios`) y tope de iteraciones
  (`max_iteraciones`). En funciones, el paso es `paso_relativo` por el rango de cada variable.
  Las restricciones se manejan por penalización. Siempre usa la misma semilla que el genético.
- **Algoritmo genético** (extra del manual).

Límite conocido: el Hill Climbing no se aplica a grafos ni laberintos (ahí se usan BFS, DFS,
UCS, Greedy y A*).

## Pruebas

```bash
python -m pytest -q          # la suite completa tarda unos minutos
```

## Entrega

Estructura del ZIP (manual §11):

```
Proyecto_EquipoXX/
├── app.py
├── integradora/
├── requirements.txt
├── README.md
├── run.sh
├── ejemplos_json/
├── tests/
├── docs/
├── Reporte.docx
├── Reporte.pdf
└── evidencias/
```
