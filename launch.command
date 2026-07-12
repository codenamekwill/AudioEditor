#!/bin/bash
cd "$(dirname "$0")"
if [ ! -x ".venv/bin/python" ]; then
  osascript -e 'display dialog "The toolkit is not installed yet. Run install.command first." buttons {"OK"} default button "OK" with icon caution' 2>/dev/null || echo "Run install.command first."
  exit 1
fi
source .venv/bin/activate
python app.py > toolkit.log 2>&1 &
PID=$!
sleep 2
if ! kill -0 "$PID" 2>/dev/null; then
  MSG=$(tail -n 20 toolkit.log | tr '\n' ' ' | sed 's/"/\\"/g')
  osascript -e "display dialog \"Audio Forensics Toolkit could not open. Error: $MSG\" buttons {\"OK\"} default button \"OK\" with icon stop" 2>/dev/null || cat toolkit.log
  exit 1
fi
