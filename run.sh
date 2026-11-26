#!/usr/bin/env bash
# Prepara el entorno (solo la primera vez) y abre la app en http://localhost:8501.
# Uso: ./run.sh            (cualquier argumento extra se pasa a streamlit)
set -e
cd "$(dirname "$0")"

python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
  echo "Se necesita Python 3.10 o más nuevo (tienes $(python3 --version 2>&1))." >&2
  exit 1
}

if [ ! -f .venv/bin/activate ]; then   # no existe o quedó a medias: se crea de nuevo
  rm -rf .venv
  python3 -m venv .venv
fi
. .venv/bin/activate
echo "Instalando dependencias: la primera vez tarda de 1 a 3 minutos y no muestra avances; no lo canceles."
pip install -q -r requirements.txt
# Streamlit pregunta un correo la primera vez que arranca (onboarding). Se evita dejando
# el archivo de credenciales con el correo vacío; solo se crea si no existe.
if [ ! -f "$HOME/.streamlit/credentials.toml" ]; then
  mkdir -p "$HOME/.streamlit"
  printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"
fi
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
echo "Listo. Abriendo la app en http://localhost:8501 (Ctrl+C para cerrarla)."
streamlit run app.py "$@"
