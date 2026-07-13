"""
JARVIS / TRILLION — main loop
Wake word -> listen -> transcribe (local) -> think (Claude API) -> speak (ElevenLabs)

Also runs a tiny local web server on http://localhost:8760 that serves the
glowing orb (orb.html) and publishes the current state so the orb can react.

Run: python jarvis.py
"""

# --- make the bundled NVIDIA CUDA libraries findable on Windows -------------
import os, glob
_here = os.path.dirname(os.path.abspath(__file__))
cuda_path = os.path.join(_here, "CUDA_Libraries")
os.environ["PATH"] = cuda_path + os.pathsep + os.environ["PATH"]
try:
    os.add_dll_directory(cuda_path)
except Exception:
    pass
for _d in glob.glob(os.path.join(_here, "venv", "Lib", "site-packages", "nvidia", "*", "bin")):
    try:
        os.add_dll_directory(_d)
        os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
    except Exception:
        pass

import json
import queue
import sys
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import numpy as np
import sounddevice as sd
import yaml

from voice import WakeWordDetector, Transcriber, Speaker
from brain import Brain
from memory import Memory

SAMPLE_RATE = 16000
BLOCK_SIZE = 1280  # 80 ms blocks @ 16 kHz — what openwakeword expects
ORB_PORT = 8760

# ---------------------------------------------------------------------------
# Shared state the orb reads. Any thread may set it; dict writes are atomic
# enough under the GIL for this simple use.
# ---------------------------------------------------------------------------
_state = {"state": "loading"}

def set_state(name: str):
    _state["state"] = name


def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Tiny web server: serves orb.html at "/" and the live state at "/state"
# ---------------------------------------------------------------------------
class _OrbHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/state"):
            body = json.dumps(_state).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        try:
            with open(os.path.join(_here, "orb.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except FileNotFoundError:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass  # keep the console clean


def start_orb_server():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", ORB_PORT), _OrbHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    except OSError:
        pass  # port busy (already running) — not fatal


# ---------------------------------------------------------------------------
# Device selection logic: selects a stable input device to prevent hangs
# ---------------------------------------------------------------------------
def find_stable_input_device() -> Optional[int]:
    """Find a stable shared-mode input device index on Windows to prevent exclusive microphone locking."""
    try:
        devices = sd.query_devices()
        
        # Find Windows audio host API indices
        wasapi_api_idx = None
        mme_api_idx = None
        ds_api_idx = None
        
        for idx, api in enumerate(sd.query_hostapis()):
            name = api["name"]
            if "WASAPI" in name:
                wasapi_api_idx = idx
            elif "MME" in name:
                mme_api_idx = idx
            elif "DirectSound" in name:
                ds_api_idx = idx

        # 1. Prefer Logitech Brio on WASAPI (modern shared mode standard)
        if wasapi_api_idx is not None:
            for idx, d in enumerate(devices):
                if d["max_input_channels"] > 0 and d["hostapi"] == wasapi_api_idx:
                    if "Logitech" in d["name"] or "BRIO" in d["name"]:
                        print(f"[Sound] Using stable shared WASAPI input device: {d['name']} (Index {idx})")
                        return idx
                        
        # 2. Fallback to Logitech Brio on MME (highly stable legacy shared mode)
        if mme_api_idx is not None:
            for idx, d in enumerate(devices):
                if d["max_input_channels"] > 0 and d["hostapi"] == mme_api_idx:
                    if "Logitech" in d["name"] or "BRIO" in d["name"]:
                        print(f"[Sound] Using stable shared MME input device: {d['name']} (Index {idx})")
                        return idx
                        
        # 3. Fallback to Logitech Brio on DirectSound
        if ds_api_idx is not None:
            for idx, d in enumerate(devices):
                if d["max_input_channels"] > 0 and d["hostapi"] == ds_api_idx:
                    if "Logitech" in d["name"] or "BRIO" in d["name"]:
                        print(f"[Sound] Using stable shared DirectSound input device: {d['name']} (Index {idx})")
                        return idx

        # 4. Fallback to default system input device (shared-mode by default)
        default_device = sd.default.device[0]
        if default_device is not None and default_device >= 0:
            print(f"[Sound] Using default input device index: {default_device}")
            return default_device
    except Exception as e:
        print(f"[Sound] Warning detecting input device: {e}")
    return None


def system_guard_daemon(cfg, brain):
    """Background daemon thread to monitor system health and trigger toast alerts for high temps/low disk."""
    import time
    time.sleep(10) # Wait for startup to settle
    print("[System Guard: Proactive health monitor active.]")
    while True:
        try:
            # 1. Check GPU Temperature (RTX 4090)
            res_gpu = subprocess.run([
                "nvidia-smi", 
                "--query-gpu=temperature.gpu", 
                "--format=csv,noheader,nounits"
            ], capture_output=True, text=True, timeout=5)
            if res_gpu.returncode == 0 and res_gpu.stdout.strip():
                temp = int(res_gpu.stdout.strip())
                if temp >= 82:
                    print(f"[System Guard Alert: GPU temperature critical at {temp}°C!]")
                    brain._run_tool("DESKTOP", f"notify:Hardware Alert|GPU Temperature critical at {temp}°C!")
                    
            # 2. Check C: Drive space
            res_disk = subprocess.run([
                "powershell", "-Command", "(Get-CimInstance Win32_LogicalDisk -Filter \"DeviceID='C:'\").FreeSpace"
            ], capture_output=True, text=True, timeout=5)
            out = res_disk.stdout.strip()
            if out:
                free_bytes = int(out)
                free_gb = free_bytes / (1024**3)
                if free_gb < 10.0:
                    print(f"[System Guard Alert: Low disk space on C: ({free_gb:.1f} GB left)]")
                    brain._run_tool("DESKTOP", f"notify:Storage Alert|C: Drive running low ({free_gb:.1f} GB left)!")
        except Exception:
            pass
        time.sleep(300) # Poll every 5 minutes


def timer_daemon(timers, mouth):
    """Daemon thread to check active timers every second and alert when expired."""
    import time
    import subprocess
    while True:
        try:
            now = time.time()
            for t in list(timers):
                if now >= t["target"]:
                    msg = t["message"]
                    print(f"\n[Timer Alert Fired: '{msg}']")
                    
                    cmd = (
                        "[void] [System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms'); "
                        "$notification = New-Object System.Windows.Forms.NotifyIcon; "
                        "$notification.Icon = [System.Drawing.SystemIcons]::Information; "
                        "$notification.BalloonTipTitle = 'Timer Alert!'; "
                        f"$notification.BalloonTipText = '{msg}'; "
                        "$notification.Visible = $true; "
                        "$notification.ShowBalloonTip(5000);"
                    )
                    subprocess.run(["powershell", "-Command", cmd], capture_output=True)
                    
                    mouth.chime()
                    mouth._speech_queue.put(f"Alert! Your timer for {msg} is finished.")
                    timers.remove(t)
        except Exception:
            pass
        time.sleep(1)


def calendar_watcher_daemon(brain, mouth):
    """Background daemon to scan Outlook calendar every 3 minutes and alert for meetings starting in the next 5 minutes."""
    import time
    import subprocess
    
    print("[Calendar Guard: Proactive meeting alert daemon active.]")
    notified_meetings = set()
    
    while True:
        try:
            cmd = (
                "$outlook = New-Object -ComObject Outlook.Application; "
                "$namespace = $outlook.GetNamespace('MAPI'); "
                "$folder = $namespace.GetDefaultFolder(9); "
                "$items = $folder.Items; "
                "$items.Sort('[Start]'); "
                "$now = Get-Date; "
                "$soon = (Get-Date).AddMinutes(5); "
                "$filtered = $items | Where-Object { $_.Start -ge $now -and $_.Start -le $soon }; "
                "if ($filtered) { "
                "  $filtered | ForEach-Object { $_.Start.ToString('HH:mm') + '|' + $_.Subject } "
                "}"
            )
            res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=8)
            out = res.stdout.strip()
            if out and "Outlook.Application" not in out and "Error" not in out:
                for line in out.splitlines():
                    if "|" in line:
                        start_time, subject = line.split("|", 1)
                        meeting_key = f"{start_time}_{subject}"
                        if meeting_key not in notified_meetings:
                            print(f"[Calendar Guard Alert: Meeting '{subject}' starting at {start_time}]")
                            mouth.chime()
                            notify_cmd = (
                                "[void] [System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms'); "
                                "$notification = New-Object System.Windows.Forms.NotifyIcon; "
                                "$notification.Icon = [System.Drawing.SystemIcons]::Information; "
                                "$notification.BalloonTipTitle = 'Meeting Starting Soon!'; "
                                f"$notification.BalloonTipText = '{subject} starts at {start_time}'; "
                                "$notification.Visible = $true; "
                                "$notification.ShowBalloonTip(5000);"
                            )
                            subprocess.run(["powershell", "-Command", notify_cmd], capture_output=True)
                            mouth._speech_queue.put(f"Alert! Your meeting: {subject}, starts at {start_time}.")
                            notified_meetings.add(meeting_key)
        except Exception:
            pass
        time.sleep(180)


def briefing_daemon(brain, memory, mouth, cfg):
    """Background daemon to run morning briefing automatically once per day at briefing_time."""
    import time
    from datetime import datetime
    
    print("[Briefing Guard: Proactive daily morning briefing daemon active.]")
    already_fired_today = None
    
    while True:
        try:
            target_time = cfg.get("briefing_time")
            if target_time:
                now_dt = datetime.now()
                current_date = now_dt.strftime("%Y-%m-%d")
                current_time = now_dt.strftime("%H:%M")
                
                if current_time >= target_time and already_fired_today != current_date:
                    print(f"[Briefing Guard: Triggering morning briefing for {current_date}]")
                    from brain import build_briefing
                    briefing_text = build_briefing(brain, memory)
                    
                    mouth.feed(briefing_text)
                    mouth.finish()
                    
                    already_fired_today = current_date
        except Exception as e:
            print(f"[Briefing Daemon Error: {e}]")
            
        time.sleep(30)


def main():
    cfg = load_config()
    set_state("loading")
    start_orb_server()
    print("Loading models — first run downloads them, be patient...")

    wake = WakeWordDetector(cfg)
    ears = Transcriber(cfg)
    mouth = Speaker(cfg, set_state_cb=set_state)
    memory = Memory(cfg)
    
    timers_list = []
    def add_timer(seconds, message):
        target = time.time() + seconds
        timers_list.append({"target": target, "message": message})
        return f"Timer set for {seconds} seconds from now: '{message}'."

    def list_timers():
        if not timers_list:
            return "You have no active timers."
        lines = []
        now = time.time()
        for i, t in enumerate(timers_list):
            remaining = int(t["target"] - now)
            lines.append(f"- Timer {i+1}: '{t['message']}' with {remaining} seconds remaining.")
        return "Active Timers:\n" + "\n".join(lines)

    def cancel_timer(identifier):
        try:
            idx = int(identifier) - 1
            if 0 <= idx < len(timers_list):
                removed = timers_list.pop(idx)
                return f"Cancelled timer for '{removed['message']}'."
        except ValueError:
            for t in list(timers_list):
                if identifier.lower() in t["message"].lower():
                    timers_list.remove(t)
                    return f"Cancelled timer for '{t['message']}'."
        return f"Could not find any active timer matching '{identifier}'."

    brain = Brain(cfg, memory, ears, add_timer_cb=add_timer, list_timers_cb=list_timers, cancel_timer_cb=cancel_timer)

    # Start proactive background system guard monitor daemon
    threading.Thread(target=system_guard_daemon, args=(cfg, brain), daemon=True).start()
    # Start background timers daemon
    threading.Thread(target=timer_daemon, args=(timers_list, mouth), daemon=True).start()
    # Start proactive background Outlook calendar watcher
    threading.Thread(target=calendar_watcher_daemon, args=(brain, mouth), daemon=True).start()
    # Start proactive background morning briefing daemon
    threading.Thread(target=briefing_daemon, args=(brain, memory, mouth, cfg), daemon=True).start()

    # Detect the most stable input device on Windows to prevent PortAudio freezes
    device_idx = find_stable_input_device()

    set_state("idle")
    print(f"\n  {cfg['assistant_name']} is online. Say '{cfg['wake_word_phrase']}' to talk.")
    print(f"  Orb: http://localhost:{ORB_PORT}\n")

    audio_q: queue.Queue = queue.Queue()
    dictation_mode = False

    def audio_callback(indata, frames, t, status):
        audio_q.put(indata.copy())

    # Single, continuous InputStream to prevent device contention in exclusive WDM-KS mode
    with sd.InputStream(device=device_idx, samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                        blocksize=BLOCK_SIZE, callback=audio_callback):
        while True:
            # --- 1. Wake word detection mode ---
            block = audio_q.get()
            if not wake.detect(block.flatten()):
                continue

            # Stop any active voice playback immediately (barge-in!)
            mouth.stop()

            # Clear accumulated blocks to align with the current speaking moment
            with audio_q.mutex:
                audio_q.queue.clear()
            
            set_state("listening")
            print("\n[listening...]")
            mouth.chime()

            # --- 2. Record voice input mode (reusing the same open stream) ---
            chunks = []
            silent_for = 0.0
            started_speaking = False
            start_time = time.time()
            max_duration = 30.0
            silence_threshold = 0.01  # float32 threshold
            silence_duration = 0.8

            while True:
                chunk_int16 = audio_q.get()
                # Convert hardware int16 to float32
                chunk_f32 = chunk_int16.astype(np.float32) / 32768.0
                chunks.append(chunk_f32)

                level = float(np.abs(chunk_f32).mean())
                elapsed = len(chunk_f32) / SAMPLE_RATE

                if level > silence_threshold:
                    started_speaking = True
                    silent_for = 0.0
                elif started_speaking:
                    silent_for += elapsed
                    if silent_for >= silence_duration:
                        break

                if time.time() - start_time > max_duration:
                    break

            audio = np.concatenate(chunks).flatten()
            
            t0 = time.time()
            text = ears.transcribe(audio)
            t_transcribe = time.time() - t0
            
            if not text.strip():
                print("[heard nothing]")
                set_state("idle")
                with audio_q.mutex:
                    audio_q.queue.clear()
                continue

            print(f"\nYou: {text}")
            print(f"  [Latency Profile: STT Transcription took {t_transcribe:.2f}s]")

            # Check for Dictation Mode activation/deactivation
            text_lower = text.lower().strip()
            
            if dictation_mode:
                if any(phrase in text_lower for phrase in ["stop dictating", "exit dictation", "turn off dictation", "stop dictation", "disable dictation", "quit dictation"]):
                    dictation_mode = False
                    print("[Dictation Guard: Deactivated]")
                    mouth.chime()
                    mouth._speech_queue.put("Dictation mode deactivated.")
                    mouth.finish()
                    set_state("idle")
                    with audio_q.mutex:
                        audio_q.queue.clear()
                    continue
                else:
                    try:
                        # Copy text to clipboard and simulate Ctrl+V to paste it instantly
                        escaped_text = text.replace("'", "''")
                        cmd = (
                            "[void] [System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms'); "
                            f"[System.Windows.Forms.Clipboard]::SetText('{escaped_text} '); "
                            "[System.Windows.Forms.SendKeys]::SendWait('^v')"
                        )
                        subprocess.run(["powershell", "-Command", cmd], capture_output=True)
                        print(f"  [Typed: {text}]")
                    except Exception as e:
                        print(f"[Dictation Error: Keystroke emulation failed: {e}]")
                    
                    set_state("idle")
                    with audio_q.mutex:
                        audio_q.queue.clear()
                    continue
            else:
                if "start dictating" in text_lower or "activate dictation" in text_lower or "dictation mode" in text_lower:
                    dictation_mode = True
                    print("[Dictation Guard: Activated]")
                    mouth.chime()
                    mouth._speech_queue.put("Dictation mode activated. I am now typing at your active cursor.")
                    mouth.finish()
                    set_state("idle")
                    with audio_q.mutex:
                        audio_q.queue.clear()
                    continue

            set_state("thinking")
            print("[thinking...]", end="", flush=True)

            t_brain_start = time.time()
            first_token_time = [None]
            
            def on_text(fragment):
                if first_token_time[0] is None:
                    first_token_time[0] = time.time()
                    print(f"\n  [Latency Profile: Time-to-First-Token (prefill + routing): {first_token_time[0] - t_brain_start:.2f}s]")
                # Visual state is toggled on actual audio start inside voice.py, not here
                mouth.feed(fragment)

            reply = brain.respond(text, on_text=on_text)
            t_brain_done = time.time()
            print(f"  [Latency Profile: Brain generation stream took {t_brain_done - t_brain_start:.2f}s]")
            
            t_mouth_start = time.time()
            mouth.finish()  # Blocks until speaking completes to avoid mic feedback loop
            t_mouth_done = time.time()
            print(f"  [Latency Profile: Mouth audio play queue wait took {t_mouth_done - t_mouth_start:.2f}s]")
            
            set_state("idle")
            print(f"\r{cfg['assistant_name']}: {reply}\n")

            memory.remember_exchange(text, reply)

            # Auto-paste if user specifically asked to "paste it" or "paste that"
            if "paste it" in text_lower or "paste that" in text_lower:
                try:
                    time.sleep(0.3)
                    subprocess.run(["powershell", "-Command", "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait('^v')"], capture_output=True)
                    print("  [Auto-Pasted Formatted Text]")
                except Exception as e:
                    print(f"[Auto-Paste Error: {e}]")

            # Clear any audio that accumulated in the queue while Trillion was speaking
            with audio_q.mutex:
                audio_q.queue.clear()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nShutting down. Goodbye.")
        sys.exit(0)
    except Exception as e:
        import traceback
        print("\n" + "="*60)
        print("CRITICAL ERROR DURING RUNTIME:")
        traceback.print_exc()
        print("="*60)
        input("\nPress Enter to exit...")
        sys.exit(1)
