"""
main.py — Main Application Orchestrator
- Leverages the refactored core package (brain, memory, voice) to implement a high-performance Hybrid cloud/local assistant.
- Implements two conversational modes: Low-Latency OpenAI Realtime Streaming (WebSockets) and local WakeWord/transcribe + multi-LLM hybrid routing.
"""

# Nvidia CUDA Path Configuration
import os
import glob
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
import sys
import time
import asyncio
import threading
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Dict, Any, List

import numpy as np
import sounddevice as sd
import yaml

from core.voice import WakeWordDetector, Transcriber, Speaker, RealtimeAudioEngine
from core.brain import Brain
from core.memory import Memory

# Constants
SAMPLE_RATE = 16000
BLOCK_SIZE = 1280
ORB_PORT = 8760

# Orb State Visualizer
_state = {"state": "loading"}


def set_state(name: str):
    _state["state"] = name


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
        pass


def start_orb_server():
    try:
        server = ThreadingHTTPServer(("127.0.0.1", ORB_PORT), _OrbHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    except OSError:
        pass


def find_stable_input_device() -> Optional[int]:
    try:
        devices = sd.query_devices()
        mme_api_idx = None
        ds_api_idx = None
        
        for idx, api in enumerate(sd.query_hostapis()):
            name = api["name"]
            if "MME" in name:
                mme_api_idx = idx
            elif "DirectSound" in name:
                ds_api_idx = idx

        if mme_api_idx is not None:
            for idx, d in enumerate(devices):
                if d["max_input_channels"] > 0 and d["hostapi"] == mme_api_idx:
                    if "Logitech" in d["name"] or "BRIO" in d["name"]:
                        print(f"[Sound] Selected stable input: {d['name']}")
                        return idx
                        
        if ds_api_idx is not None:
            for idx, d in enumerate(devices):
                if d["max_input_channels"] > 0 and d["hostapi"] == ds_api_idx:
                    if "Logitech" in d["name"] or "BRIO" in d["name"]:
                        return idx

        default_device = sd.default.device[0]
        if default_device is not None and default_device >= 0:
            return default_device
    except Exception as e:
        print(f"[Sound warning] input device query failed: {e}")
    return None


# Background Daemons
def system_guard_daemon(cfg, brain):
    time.sleep(10)
    print("[System Guard: Monitoring RTX 4090 & storage health...]")
    while True:
        try:
            # Check GPU Temp
            res_gpu = subprocess.run([
                "nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"
            ], capture_output=True, text=True, timeout=5)
            if res_gpu.returncode == 0 and res_gpu.stdout.strip():
                temp = int(res_gpu.stdout.strip())
                if temp >= 82:
                    brain._run_tool_sync("DESKTOP", f"notify:Hardware Alert|RTX 4090 critical temperature: {temp}°C!")
                    
            # Check Storage C:
            res_disk = subprocess.run([
                "powershell", "-Command", "(Get-CimInstance Win32_LogicalDisk -Filter \"DeviceID='C:'\").FreeSpace"
            ], capture_output=True, text=True, timeout=5)
            if res_disk.stdout.strip():
                free_gb = int(res_disk.stdout.strip()) / (1024**3)
                if free_gb < 10.0:
                    brain._run_tool_sync("DESKTOP", f"notify:Storage Alert|C: drive low space: {free_gb:.1f} GB left!")
        except Exception:
            pass
        time.sleep(300)


def timer_daemon(timers, mouth):
    while True:
        try:
            now = time.time()
            for t in list(timers):
                if now >= t["target"]:
                    print(f"\n[Timer Alert: {t['message']}]")
                    mouth.chime()
                    mouth.speak(f"Alert! Your timer for {t['message']} is finished.")
                    timers.remove(t)
        except Exception:
            pass
        time.sleep(1)


def calendar_watcher_daemon(brain, mouth):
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
                "if ($filtered) { $filtered | ForEach-Object { $_.Start.ToString('HH:mm') + '|' + $_.Subject } }"
            )
            res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, timeout=8)
            out = res.stdout.strip()
            if out and "Outlook" not in out:
                for line in out.splitlines():
                    if "|" in line:
                        start_time, subject = line.split("|", 1)
                        meeting_key = f"{start_time}_{subject}"
                        if meeting_key not in notified_meetings:
                            mouth.chime()
                            mouth.speak(f"Alert! Meeting {subject} starts at {start_time}.")
                            notified_meetings.add(meeting_key)
        except Exception:
            pass
        time.sleep(180)


def load_config() -> Dict[str, Any]:
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Async Application Loop
async def async_main():
    cfg = load_config()
    set_state("loading")
    start_orb_server()
    print("Initializing Jarvis Hybrid cloud/local voice channels...")

    # Load modules
    wake = WakeWordDetector(cfg)
    ears = Transcriber(cfg)
    mouth = Speaker(cfg, set_state_cb=set_state)
    memory = Memory(cfg)

    timers_list = []
    def add_timer(seconds, message):
        timers_list.append({"target": time.time() + seconds, "message": message})
        return f"Timer set for {seconds} seconds."

    brain = Brain(cfg, memory, ears, add_timer_cb=add_timer)

    # Start Daemons
    threading.Thread(target=system_guard_daemon, args=(cfg, brain), daemon=True).start()
    threading.Thread(target=timer_daemon, args=(timers_list, mouth), daemon=True).start()
    threading.Thread(target=calendar_watcher_daemon, args=(brain, mouth), daemon=True).start()

    device_idx = find_stable_input_device()
    set_state("idle")
    
    use_realtime = cfg.get("use_openai_realtime", False)
    realtime_engine = RealtimeAudioEngine(cfg, set_state_cb=set_state)

    print(f"\n  Jarvis is online. Say '{cfg['wake_word_phrase']}' to wake her.")
    print(f"  Visual Interface: http://localhost:{ORB_PORT}\n")

    audio_q = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def callback(indata, frames, time_info, status):
        loop.call_soon_threadsafe(audio_q.put_nowait, indata.copy())

    # Continuous microphone input stream
    stream = sd.InputStream(
        device=device_idx, samplerate=SAMPLE_RATE, channels=1,
        dtype="int16", blocksize=BLOCK_SIZE, callback=callback
    )

    with stream:
        while True:
            # 1. Listening for Wake Word
            block = await audio_q.get()
            if not wake.detect(block.flatten()):
                continue

            mouth.stop()
            
            # Flush queue
            while not audio_q.empty():
                audio_q.get_nowait()

            set_state("listening")
            mouth.chime()
            print("\n[Listening...]")

            if use_realtime:
                # Realtime streaming mode (WebSockets to OpenAI)
                system_prompt = f"{brain.personality}\n\nUser Profile:\n{memory.get_profile()}"
                connected = await realtime_engine.connect(system_prompt)
                if connected:
                    # Run receive loop as a background task
                    rx_task = asyncio.create_task(realtime_engine.receive_loop(print))
                    
                    # Record and stream audio blocks
                    silent_blocks = 0
                    while realtime_engine.is_connected:
                        chunk_int16 = await audio_q.get()
                        await realtime_engine.send_audio_chunk(chunk_int16)
                        
                        # Simplistic silence exit condition
                        level = np.abs(chunk_int16).mean()
                        if level < 250:
                            silent_blocks += 1
                        else:
                            silent_blocks = 0
                        if silent_blocks > 30:  # ~2.4 seconds of silence
                            break
                            
                    await realtime_engine.disconnect()
                    rx_task.cancel()
                    set_state("idle")
                    continue

            # Default Hybrid cloud/local pipeline fallback (Whisper + Ollama/Claude/Gemini)
            chunks = []
            silent_for = 0.0
            started_speaking = False
            silence_threshold = 0.01
            silence_duration = 0.8
            start_time = time.time()
            max_duration = 30.0

            while True:
                chunk_int16 = await audio_q.get()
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
                else:
                    # If woke up but no speech started within 4.0 seconds, cancel
                    if time.time() - start_time > 4.0:
                        break

                if time.time() - start_time > max_duration:
                    break

            if not chunks or not started_speaking:
                set_state("idle")
                continue

            audio = np.concatenate(chunks).flatten()
            text = await loop.run_in_executor(None, lambda: ears.transcribe(audio))
            if not text.strip():
                set_state("idle")
                continue

            print(f"\nYou: {text}")
            set_state("thinking")
            
            # Process response asynchronously
            reply = await brain.respond(text, on_text=mouth.feed)
            mouth.finish()
            set_state("idle")
            print(f"Jarvis: {reply}\n")

            # Flush any audio accumulated in the queue while Jarvis was speaking
            while not audio_q.empty():
                try:
                    audio_q.get_nowait()
                except asyncio.QueueEmpty:
                    break


if __name__ == "__main__":
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\nShutdown complete.")
