#!/bin/bash
export PYTHONPATH="$(dirname "$0")"
exec .venv/bin/python3 scripts/run_experiment.py "$@"
