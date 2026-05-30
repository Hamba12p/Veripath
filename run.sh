#!/bin/bash
cd "$(dirname "$0")"
source ../venv/Scripts/activate
export PYTHONPATH=.
python eids/main.py
