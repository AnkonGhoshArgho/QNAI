#!/usr/bin/env sh
set -eu
QNAI_PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
QNAI_PROJECT_PYTHON="${QNAI_PYTHON:-$QNAI_PROJECT_ROOT/.venv/bin/python}"
export PYTHONPATH="$QNAI_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$QNAI_PROJECT_PYTHON" -m qnai "$@"
