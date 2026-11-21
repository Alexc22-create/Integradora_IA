"""Configuración común de las pruebas."""
import matplotlib

# Backend sin ventana: evita abrir interfaces gráficas durante las pruebas.
matplotlib.use("Agg")
