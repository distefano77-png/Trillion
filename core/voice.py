"""
core/voice.py — Low-Latency Voice Engine
- WakeWordDetector: openWakeWord, fully local.
- Transcriber: local faster-whisper on CUDA.
- Speaker: ElevenLabs and Local Fallback Text-to-Speech.
- RealtimeAudioEngine: Persistent WebSocket connection utilizing OpenAI's Realtime API.
"""

import io
import os
import re
import asyncio
import base64
import json
import queue
import threading
from pathlib import Path
from typing import Callable, Optional, Dict, Any

import numpy as np
import sounddevice as sd

# Try importing websockets
try:
    import websockets
except ImportError:
    import subprocess
    import sys
    print("[Installing 'websockets' package dynamically for OpenAI Realtime support...]")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "websockets"])
        import websockets
    except Exception as e:
        print(f"[Warning: Failed to install 'websockets': {e}]")
        websockets = None


# --------------------------------------------------------------------------- #
# Wake word (Local)
# --------------------------------------------------------------------------- #
class WakeWordDetector:
    def __init__(self, cfg: Dict[str, Any]):
        from openwakeword.model import Model as OWWModel
        import openwakeword.utils
        openwakeword.utils.download_models()
        self.model = OWWModel(
            wakeword_models=[cfg.get("wake_word_model", "hey_jarvis")],
            inference_framework="onnx",
        )
        self.threshold = cfg.get("wake_word_threshold", 0.5)

    def detect(self, int16_block: np.ndarray) -> bool:
        prediction = self.model.predict(int16_block)
        return any(score >= self.threshold for score in prediction.values())


# --------------------------------------------------------------------------- #
# Speech-to-text (Local GPU)
# --------------------------------------------------------------------------- #
class Transcriber:
    def __init__(self, cfg: Dict[str, Any]):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(
            cfg.get("whisper_model", "distil-large-v3"),
            device="cuda",
            compute_type="float16",
        )
        self.language = cfg.get("language", None)

    def transcribe(self, audio_f32: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            audio_f32,
            language=self.language,
            vad_filter=True,
        )
        return " ".join(seg.text for seg in segments).strip()


# --------------------------------------------------------------------------- #
# Text-to-speech (ElevenLabs & Local Fallback)
# --------------------------------------------------------------------------- #
class Speaker:
    SENTENCE_END = re.compile(r"([.!?…]+[\s\"']*)")

    def __init__(self, cfg: Dict[str, Any], set_state_cb: Optional[Callable[[str], None]] = None):
        self.cfg = cfg
        self.set_state_cb = set_state_cb
        self.voice_id = cfg.get("elevenlabs_voice_id", "")
        self.model_id = cfg.get("elevenlabs_model", "eleven_flash_v2_5")
        self.output_device = cfg.get("sounddevice_output_device", None)
        self._buffer = ""
        self._play_lock = threading.Lock()
        
        # Async Speech Queue
        self._speech_queue = queue.Queue()
        self._speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._speech_thread.start()

    def _speech_worker(self):
        while True:
            sentence = self._speech_queue.get()
            if sentence is None:
                break
            try:
                self.speak(sentence)
            except Exception as e:
                print(f"[Sound Error: Speech worker execution failed: {e}]")
            finally:
                self._speech_queue.task_done()
                if self._speech_queue.empty():
                    if self.set_state_cb:
                        self.set_state_cb("idle")

    def chime(self):
        """Short audio cue using sounddevice."""
        try:
            t = np.linspace(0, 0.12, int(0.12 * 48000), dtype=np.float32)
            tone = 0.2 * np.sin(2 * np.pi * 880 * t)
            tone_int16 = (tone * 32767.0).astype(np.int16)
            sd.play(tone_int16, 48000, device=self.output_device)
            sd.wait()
        except Exception as e:
            print(f"[Sound Error: Chime failed: {e}]")

    def feed(self, text_fragment: str):
        self._buffer += text_fragment
        while True:
            match = self.SENTENCE_END.search(self._buffer)
            if not match:
                break
            sentence = self._buffer[: match.end()]
            self._buffer = self._buffer[match.end():]
            if sentence.strip():
                self._speech_queue.put(sentence.strip())

    def finish(self):
        if self._buffer.strip():
            self._speech_queue.put(self._buffer.strip())
        self._buffer = ""
        self._speech_queue.join()

    def stop(self):
        while not self._speech_queue.empty():
            try:
                self._speech_queue.get_nowait()
                self._speech_queue.task_done()
            except Exception:
                break
        try:
            sd.stop()
        except Exception:
            pass
        if self.set_state_cb:
            self.set_state_cb("idle")

    def speak(self, sentence: str):
        """Invoke ElevenLabs or local fallback text-to-speech."""
        try:
            # 1. ElevenLabs TTS Call
            from elevenlabs.client import ElevenLabs
            api_key = os.environ.get("ELEVENLABS_API_KEY", "")
            if api_key:
                client = ElevenLabs(api_key=api_key)
                audio_stream = client.text_to_speech.convert(
                    voice_id=self.voice_id,
                    model_id=self.model_id,
                    text=sentence,
                    output_format="mp3_44100_128",
                )
                audio_bytes = b"".join(audio_stream)
                self._play_mp3(audio_bytes)
                return
        except Exception as e:
            print(f"[Sound Error: ElevenLabs failed: {e}]")
        
        # 2. Local Fallback via PowerShell
        self._speak_local_fallback(sentence)

    def _speak_local_fallback(self, sentence: str):
        import subprocess
        print(f"[Sound] Speaking locally fallback: '{sentence}'")
        try:
            if self.set_state_cb:
                self.set_state_cb("speaking")
            escaped_text = sentence.replace("'", "''")
            cmd = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{escaped_text}')"
            subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=12)
        except Exception as e:
            print(f"[Sound Error: Fallback speech failed: {e}]")

    def _play_mp3(self, data: bytes):
        from pydub import AudioSegment
        try:
            seg = AudioSegment.from_file(io.BytesIO(data), format="mp3")
            samples = np.array(seg.get_array_of_samples())
            if seg.sample_width == 2:
                samples = samples.astype(np.int16)
            else:
                samples = samples.astype(np.float32)
                samples /= 2 ** (8 * seg.sample_width - 1)

            if seg.channels == 2:
                samples = samples.reshape((-1, 2))

            target_rate = 48000
            if seg.frame_rate != target_rate:
                num_samples_original = len(samples)
                num_samples_target = int(num_samples_original * target_rate / seg.frame_rate)
                x_original = np.linspace(0, 1, num_samples_original)
                x_target = np.linspace(0, 1, num_samples_target)
                
                if samples.ndim == 1:
                    samples = np.interp(x_target, x_original, samples).astype(samples.dtype)
                else:
                    left = np.interp(x_target, x_original, samples[:, 0])
                    right = np.interp(x_target, x_original, samples[:, 1])
                    samples = np.column_stack((left, right)).astype(samples.dtype)
                play_rate = target_rate
            else:
                play_rate = seg.frame_rate

            if self.set_state_cb:
                self.set_state_cb("speaking")

            with self._play_lock:
                sd.play(samples, play_rate, device=self.output_device)
                sd.wait()
        except Exception as e:
            print(f"[Sound Error: MP3 playback failed: {e}]")


# --------------------------------------------------------------------------- #
# OpenAI Realtime WebSocket Engine (Low-Latency)
# --------------------------------------------------------------------------- #
class RealtimeAudioEngine:
    def __init__(self, cfg: Dict[str, Any], set_state_cb: Optional[Callable[[str], None]] = None):
        self.cfg = cfg
        self.set_state_cb = set_state_cb
        self.api_key = cfg.get("openai_api_key") or os.environ.get("OPENAI_API_KEY", "")
        self.model = cfg.get("openai_realtime_model", "gpt-4o-realtime-preview-2024-10-01")
        self.url = f"wss://api.openai.com/v1/realtime?model={self.model}"
        self.websocket = None
        self.is_connected = False

    async def connect(self, system_instruction: str):
        if not websockets:
            print("[Realtime Error: 'websockets' library is missing. Cannot initialize OpenAI Realtime API.]")
            return False

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "OpenAI-Beta": "realtime=v1"
        }
        try:
            self.websocket = await websockets.connect(self.url, extra_headers=headers)
            self.is_connected = True
            
            # Configure Realtime Session
            config_event = {
                "type": "session.update",
                "session": {
                    "modalities": ["text", "audio"],
                    "instructions": system_instruction,
                    "voice": "alloy",
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.5,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 600
                    }
                }
            }
            await self.websocket.send(json.dumps(config_event))
            print("[Realtime Voice Engine: Connected to OpenAI Realtime API]")
            return True
        except Exception as e:
            print(f"[Realtime Voice Engine: Connection failed: {e}]")
            self.is_connected = False
            return False

    async def disconnect(self):
        if self.websocket:
            await self.websocket.close()
        self.is_connected = False
        print("[Realtime Voice Engine: Disconnected]")

    async def send_audio_chunk(self, chunk_int16: np.ndarray):
        """Stream raw PCM16 audio blocks to OpenAI Realtime API."""
        if not self.is_connected or not self.websocket:
            return
        
        audio_b64 = base64.b64encode(chunk_int16.tobytes()).decode("utf-8")
        append_event = {
            "type": "input_audio_buffer.append",
            "audio": audio_b64
        }
        await self.websocket.send(json.dumps(append_event))

    async def receive_loop(self, on_text: Callable[[str], None]):
        """Listen to incoming real-time audio and text responses from OpenAI."""
        if not self.is_connected or not self.websocket:
            return
        
        # Audio output buffer
        audio_buffer = bytearray()
        
        try:
            async for message in self.websocket:
                event = json.loads(message)
                event_type = event.get("type")
                
                # Receive incremental text transcript
                if event_type == "response.audio_transcript.delta":
                    text_delta = event.get("delta", "")
                    on_text(text_delta)
                    
                # Receive incremental audio output delta
                elif event_type == "response.audio.delta":
                    audio_delta = base64.b64decode(event.get("delta", ""))
                    audio_buffer.extend(audio_delta)
                    
                # Realtime response finished
                elif event_type == "response.done":
                    # Play the gathered PCM16 stream
                    if audio_buffer:
                        if self.set_state_cb:
                            self.set_state_cb("speaking")
                        pcm_data = np.frombuffer(audio_buffer, dtype=np.int16)
                        sd.play(pcm_data, 24000)
                        sd.wait()
                        audio_buffer.clear()
                    if self.set_state_cb:
                        self.set_state_cb("idle")
                        
        except Exception as e:
            print(f"[Realtime Voice Engine: Receive loop error: {e}]")
            self.is_connected = False
