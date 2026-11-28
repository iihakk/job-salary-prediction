#!/bin/sh
# (re)starts the model service in the background with the demo settings; log in logs/server.log
cd "$(dirname "$0")/.."
pkill -9 -f "run_server.py" 2>/dev/null; sleep 1
RETRAIN_EVERY_S="${RETRAIN_EVERY_S:-60}" MIN_NEW_FEEDBACK="${MIN_NEW_FEEDBACK:-100}" nohup .venv/bin/python run_server.py > logs/server.log 2>&1 &
for i in $(seq 1 90); do sleep 1; curl -s -m 1 http://127.0.0.1:8000/health >/dev/null 2>&1 && echo "server up" && exit 0; done
echo "server did not start, see logs/server.log"; exit 1
