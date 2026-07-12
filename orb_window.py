"""
orb_window.py — a small, frameless, always-on-top window showing Trillion's orb.
It simply points a lightweight webview at the local orb server started by jarvis.py.

Run automatically by start_trillion.bat, or on its own:  pythonw orb_window.py
Drag the orb to move it. Close it any time — the assistant keeps running.
"""

import time
import urllib.request

URL = "http://localhost:8760/"


def _wait_for_server(timeout=60):
    """Give jarvis.py a moment to bring the orb server up."""
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(URL, timeout=1)
            return True
        except Exception:
            time.sleep(0.4)
    return False


def main():
    import webview  # imported here so a missing package fails gracefully
    _wait_for_server()
    webview.create_window(
        "Trillion",
        URL,
        width=300,
        height=320,
        resizable=False,
        frameless=True,
        easy_drag=True,
        on_top=True,
        background_color="#05070d",
    )
    webview.start()


if __name__ == "__main__":
    main()
