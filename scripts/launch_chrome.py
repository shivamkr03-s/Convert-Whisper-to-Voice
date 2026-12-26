"""Launch the local recorder in Chrome only after checking the app is reachable."""
import os
import socket
import subprocess
import sys
import time
from http.client import HTTPConnection
from pathlib import Path


def healthy(port):
    conn = HTTPConnection("127.0.0.1", port, timeout=0.75)
    try:
        conn.request("GET", "/")
        response = conn.getresponse()
        if response.status != 200 or b"SwarAI" not in response.read(4096):
            return False
        conn.close()
        conn.request("GET", "/api/health")
        response = conn.getresponse()
        return response.status == 200 and b'"ok"' in response.read(256)
    except OSError:
        return False
    finally:
        conn.close()


def launch(port=8765):
    if not healthy(port):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1",port))
            except OSError:
                sock.bind(("127.0.0.1",0))
                port = sock.getsockname()[1]
        process = subprocess.Popen([sys.executable, "-m", "backend.preview"],
                                   env=dict(os.environ, SWAR_PORT=str(port)),
                                   creationflags=subprocess.CREATE_NEW_CONSOLE)
        for _ in range(50):
            if process.poll() is not None:
                return 1
            if healthy(port):
                break
            time.sleep(.2)
        else:
            return 1
    url = f"http://127.0.0.1:{port}/"
    print(url)
    for key in ("PROGRAMFILES","PROGRAMFILES(X86)","LOCALAPPDATA"):
        path = Path(os.environ.get(key,""))/"Google/Chrome/Application/chrome.exe"
        if path.is_file():
            subprocess.Popen([str(path),url])
            return 0
    os.startfile(url)
    return 0


if __name__=="__main__":
    sys.exit(launch(int(os.getenv("SWAR_PORT","8765"))))
