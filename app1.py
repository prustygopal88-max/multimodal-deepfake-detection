# Veritas AI - Multimodal Media Forensics Suite
# Compatibility wrapper for app1.py
from app import app

if __name__ == "__main__":
    print("[*] Starting Veritas AI on Port 5001...")
    app.run(debug=True, host="127.0.0.1", port=5001)