import subprocess
import sys
import time
import webbrowser
import os


# ==================================================
# Paths
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

BACKEND_DIR = os.path.join(
    BASE_DIR,
    "backend"
)

FRONTEND_DIR = os.path.join(
    BASE_DIR,
    "frontend"
)


# ==================================================
# Start backend
# ==================================================

print("Starting backend...")

backend_process = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000"
    ],
    cwd=BACKEND_DIR
)


# ==================================================
# Start frontend
# ==================================================

print("Starting frontend...")

frontend_process = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "http.server",
        "5500"
    ],
    cwd=FRONTEND_DIR
)


# ==================================================
# Wait for servers
# ==================================================

time.sleep(2)


# ==================================================
# Open website
# ==================================================

print()
print("==========================================")
print("PDF OCR Website Started")
print("==========================================")
print()
print("Frontend:")
print("http://127.0.0.1:5500")
print()
print("Backend:")
print("http://127.0.0.1:8000")
print()
print("Swagger:")
print("http://127.0.0.1:8000/docs")
print()
print("Press CTRL+C to stop both servers.")
print("==========================================")


webbrowser.open(
    "http://127.0.0.1:5500"
)


# ==================================================
# Keep app.py running
# ==================================================

try:

    while True:
        time.sleep(1)

except KeyboardInterrupt:

    print()
    print("Stopping servers...")

    backend_process.terminate()
    frontend_process.terminate()

    backend_process.wait()
    frontend_process.wait()

    print("Servers stopped.")