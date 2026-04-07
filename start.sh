#!/bin/bash
echo "🌊 Pacific Financial Analyzer"
echo "=============================="

# Install deps if needed
if ! python3 -c "import flask" 2>/dev/null; then
  echo "Installing dependencies..."
  pip3 install -r requirements.txt
fi

echo "Starting server at http://localhost:5000"
echo "Press Ctrl+C to stop"
echo ""
python3 server.py
