#!/usr/bin/env bash
# Ejecuta la comprobación en Docker y deja los logs en docker-check-logs/<fecha>/.
# Uso (desde la raíz del repo, con las tres imágenes ya disponibles):  bash tests/docker/run.sh
set -u
cd "$(dirname "$0")/../.."
python3 tests/docker/docker_check.py "$@"
code=$?
latest=$(ls -1d docker-check-logs/* 2>/dev/null | tail -n 1)
echo
echo "Código de salida: $code"
echo "Envíame estos dos archivos: $latest/summary.txt y $latest/run.log (y, si hay FAIL, $latest/nodes/*.log)"
exit $code
