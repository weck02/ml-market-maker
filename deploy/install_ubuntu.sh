#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip git tmux
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
mkdir -p data logs ml/model_store research

if [ "${1:-}" = "--service" ]; then
  sudo tee /etc/systemd/system/mm-recorder.service >/dev/null <<EOF
[Unit]
Description=ML market maker L2 recorder
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$PWD
ExecStart=$PWD/.venv/bin/python main.py --mode record
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable --now mm-recorder
  echo "Recorder fut: journalctl -u mm-recorder -f"
else
  echo "Kesz. Inditas: .venv/bin/python main.py --mode record"
fi
