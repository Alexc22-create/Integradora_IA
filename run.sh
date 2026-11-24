#!/usr/bin/env bash
# Prepara el entorno (solo la primera vez) y abre la app en http://localhost:8501.
# Uso: ./run.sh            (cualquier argumento extra se pasa a streamlit)
set -e
cd "$(dirname "$0")"

python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
  echo "Se necesita Python 3.10 o más nuevo (tienes $(python3 --version 2>&1))." >&2
  exit 1
}

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
. .venv/bin/activate
pip install -q -r requirements.txt
streamlit run app.py "$@"
