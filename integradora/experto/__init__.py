"""Sistema experto que recomienda qué algoritmos usar según el problema cargado.

- ``hechos``: extrae del problema los hechos con los que razonan las reglas.
- ``reglas``: la base de conocimientos (reglas SI-ENTONCES con su razón en español).
- ``motor``: el motor de inferencia (encadenamiento hacia adelante en dos estratos).
- ``exportar``: vuelca la base de reglas a un documento Markdown
  (``python -m integradora.experto.exportar``).
"""
