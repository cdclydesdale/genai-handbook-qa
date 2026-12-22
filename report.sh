#!/usr/bin/env bash
set -eu
mkdir -p reports
export HANDBOOK_OFFLINE="${HANDBOOK_OFFLINE:-1}"
uv run --locked --group reporting python -m pytest -m 'not live' \
  --alluredir=reports/allure-results/offline --clean-alluredir --allure-no-capture \
  --html=reports/tests.html --self-contained-html --junitxml=reports/tests.xml \
  --cov --cov-report=term-missing --cov-report=html:reports/coverage "$@"
