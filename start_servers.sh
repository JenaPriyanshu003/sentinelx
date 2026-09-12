#!/bin/bash

echo "======================================================="
echo "Checking Dependencies and Starting SentinelX Servers"
echo "======================================================="

echo ""
echo "[*] Checking backend dependencies..."
if [ -d "venv_gpu" ]; then
    VENV_DIR="venv_gpu"
elif [ -d "venv" ]; then
    VENV_DIR="venv"
else
    echo "[*] Creating virtual environment..."
    python3 -m venv venv
    VENV_DIR="venv"
fi

source $VENV_DIR/bin/activate
# Quietly install missing requirements (skips already installed)
python3 -m pip install -q -r requirements.txt
echo "[*] Backend dependencies verified!"

echo ""
echo "[*] Checking frontend dependencies..."
cd frontend
if [ ! -d "node_modules" ]; then
    echo "[*] Node modules missing. Installing..."
    npm install
else
    echo "[*] Frontend dependencies already installed. Skipping!"
fi
cd ..

echo ""
echo "[*] Starting Render.com Background Keep-Alive Service..."
(
  RENDER_URL="https://sentinelx-backend-rc6s.onrender.com/"
  while true; do
      curl -s -o /dev/null --max-time 60 "$RENDER_URL" > /dev/null 2>&1
      sleep 600
  done
) &
KEEP_ALIVE_PID=$!

echo ""
echo "======================================================="
echo "Starting Servers..."
echo "======================================================="

# Ensure we shut down both if you hit CTRL+C
trap 'kill %1 2>/dev/null; kill $BACKEND_PID 2>/dev/null; kill $KEEP_ALIVE_PID 2>/dev/null' EXIT SIGINT SIGTERM

echo "Starting SentinelX Backend on http://127.0.0.1:8000"
source $VENV_DIR/bin/activate
# Run backend in the background
python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

echo "Starting SentinelX Frontend on http://127.0.0.1:5173"
cd frontend
# Run frontend in the foreground
npm run dev
