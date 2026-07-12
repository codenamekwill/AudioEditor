#!/bin/bash
set -e
cd "$(dirname "$0")"
clear
printf 'Audio Forensics Toolkit installer\n\n'
PY=""
for CANDIDATE in python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$CANDIDATE" >/dev/null 2>&1; then PY="$(command -v "$CANDIDATE")"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3 was not found. Install Python 3 from python.org, then run this installer again."
  read -r -p "Press Return to close..."
  exit 1
fi
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
xattr -dr com.apple.quarantine . 2>/dev/null || true
echo
printf 'Installation complete. Double-click launch.command to open the toolkit.\n'
read -r -p "Press Return to close..."
