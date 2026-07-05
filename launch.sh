#!/bin/bash
# Resolve this script's own directory so eatmo runs from wherever it's installed.
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$DIR"
exec venv/bin/python main.py "$@"
