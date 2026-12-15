#!/usr/bin/env bash
# Lance un script Python du projet avec Spark 3.5.8 dans WSL Ubuntu (pas besoin de hadoop.dll).
# Depuis PowerShell :  wsl -d Ubuntu -- bash run_wsl.sh run_etl.py
# Spark est extrait une fois dans ~/opt depuis l'archive officielle déjà téléchargée.
set -e
cd "$(dirname "$0")"

export SPARK_HOME="$HOME/opt/spark-3.5.8-bin-hadoop3"
if [ ! -d "$SPARK_HOME" ]; then
  mkdir -p "$HOME/opt"
  tar -xzf "/mnt/c/Users/HP/Downloads/spark-3.5.8-bin-hadoop3.tgz" -C "$HOME/opt"
fi
export PYTHONPATH="$SPARK_HOME/python:$SPARK_HOME/python/lib/py4j-0.10.9.7-src.zip:$PWD"
export PYSPARK_PYTHON=python3
export PYSPARK_DRIVER_PYTHON=python3
export SPARK_DRIVER_MEMORY="${SPARK_DRIVER_MEMORY:-1g}"
export PYTHONIOENCODING=utf-8

python3 "$@"
