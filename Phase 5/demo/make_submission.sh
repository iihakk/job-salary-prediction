#!/bin/sh
# builds submission/Phase5_source_code.zip (source of the model service and the clients, data, results, tests)
cd "$(dirname "$0")/.."
mkdir -p submission
rm -f submission/Phase5_source_code.zip
zip -q -r submission/Phase5_source_code.zip README.md requirements.txt run_server.py salary server/__init__.py server/app.py clients model data tests \
  demo/DEMO_SCRIPT.md demo/scenarios.py demo/record_demo.py demo/restart.sh demo/make_submission.sh results \
  report/make_numbers.py -x "*/__pycache__/*" "*.pyc" "*/.DS_Store" "results/grid_runs.csv"
cp report/main.pdf submission/Phase5_Report.pdf 2>/dev/null
unzip -l submission/Phase5_source_code.zip | tail -1
ls -la submission
