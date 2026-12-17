"""Start ScanAttend.

    python run.py              # http://localhost:5000  (camera works on this computer)
    python run.py --https      # https on your Wi-Fi IP, so phones can use the live camera
"""
import argparse
import socket

from scanattend.app import create_app

app = create_app()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--https", action="store_true", help="serve over https with a self-signed certificate")
    a = ap.parse_args()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]; s.close()
    except OSError:
        ip = "localhost"
    import pytesseract
    import scanattend.recognize  # noqa: F401  (sets the Tesseract path on Windows)
    try:
        print("  Tesseract OCR", pytesseract.get_tesseract_version(), "found")
    except Exception:
        print("\n  !! Tesseract OCR NOT FOUND - scanning will fail.\n"
              "     Install it from https://github.com/UB-Mannheim/tesseract/wiki\n"
              "     or set TESSERACT_CMD to the full path of tesseract.exe\n")
    scheme = "https" if a.https else "http"
    print(f"\n  ScanAttend running:\n    this computer : {scheme}://localhost:{a.port}\n"
          f"    phone (same Wi-Fi): {scheme}://{ip}:{a.port}\n")
    app.run(host=a.host, port=a.port, threaded=True, ssl_context="adhoc" if a.https else None)
