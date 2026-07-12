"""
voice.py — ears and mouth
- WakeWordDetector: openWakeWord, fully local
- Transcriber: faster-whisper on your RTX 4090 (CUDA), fully local
- Speaker: ElevenLabs streaming TTS with sentence-level chunking for low latency
"""

import io
import os
import re
import threading
import queue
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Wake word
# --------------------------------------------------------------------------- #
class WakeWordDetector:
    def __init__(self, cfg: dict):
        from openwakeword.model import Model as OWWModel
        import openwakeword.utils
        openwakeword.utils.download_models()  # no-op if already present
        self.model = OWWModel(
            wakeword_models=[cfg["wake_word_model"]],
            inference_framework="onnx",
        )
        self.threshold = cfg.get("wake_word_threshold", 0.5)

    def detect(self, int16_block: np.ndarray) -> bool:
        prediction = self.model.predict(int16_block)
        return any(score >= self.threshold for score in prediction.values())


# --------------------------------------------------------------------------- #
# Speech-to-text (local, GPU)
# --------------------------------------------------------------------------- #
class Transcriber:
    def __init__(self, cfg: dict):
        from faster_whisper import WhisperModel
        # distil-large-v3 = near large-v3 quality at ~2x speed. On a 4090 this
        # transcribes a sentence in a fraction of a second.
        self.model = WhisperModel(
            cfg.get("whisper_model", "distil-large-v3"),
            device="cuda",
            compute_type="float16",
        )
        self.language = cfg.get("language", None)  # None = autodetect (handy for EN/IT/DE)

    def transcribe(self, audio_f32: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            audio_f32,
            language=self.language,
            vad_filter=True,
        )
        return " ".join(seg.text for seg in segments).strip()


# --------------------------------------------------------------------------- #
# Text-to-speech (ElevenLabs, streaming)
# --------------------------------------------------------------------------- #
class Speaker:
    """
    Receives text incrementally via feed() while Claude streams its answer.
    Speaks sentence-by-sentence so the first words play while the rest is
    still being generated — this is what keeps latency Jarvis-like.
    """

    SENTENCE_END = re.compile(r"([.!?…]+[\s\"']*)")

    def __init__(self, cfg: dict, set_state_cb=None):
        from elevenlabs.client import ElevenLabs
        self.client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])
        self.voice_id = cfg["elevenlabs_voice_id"]
        self.model_id = cfg.get("elevenlabs_model", "eleven_flash_v2_5")
        self.output_device = cfg.get("sounddevice_output_device", None)
        self._buffer = ""
        self._play_lock = threading.Lock()
        self.set_state_cb = set_state_cb

        # Asynchronous speech queue to prevent blocking the LLM generation loop
        self._speech_queue = queue.Queue()
        self._speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._speech_thread.start()

    def _speech_worker(self):
        """Worker thread that processes the speech queue sequentially."""
        while True:
            sentence = self._speech_queue.get()
            if sentence is None:
                break
            try:
                self._speak_raw(sentence)
            except Exception as e:
                print(f"[Sound] Speech worker error: {e}")
            finally:
                self._speech_queue.task_done()
                # If no more sentences are queued, return visual orb to idle
                if self._speech_queue.empty():
                    if self.set_state_cb:
                        self.set_state_cb("idle")

    def chime(self):
        """Short audio cue after wake word. Simple beep via sounddevice."""
        import sounddevice as sd
        try:
            t = np.linspace(0, 0.12, int(0.12 * 48000), dtype=np.float32)
            tone = 0.2 * np.sin(2 * np.pi * 880 * t)
            tone_int16 = (tone * 32767.0).astype(np.int16)
            sd.play(tone_int16, 48000, device=self.output_device)
            sd.wait()
        except Exception as e:
            print(f"[Sound] Warning chime playback failed: {e}")

    def feed(self, text_fragment: str):
        """Called for every streamed token/fragment from Claude."""
        self._buffer += text_fragment
        # Queue any complete sentences in the buffer
        while True:
            match = self.SENTENCE_END.search(self._buffer)
            if not match:
                break
            sentence = self._buffer[: match.end()]
            self._buffer = self._buffer[match.end():]
            if sentence.strip():
                self._speech_queue.put(sentence.strip())

    def finish(self):
        """Flush whatever is left after the stream ends."""
        if self._buffer.strip():
            self._speech_queue.put(self._buffer.strip())
        self._buffer = ""
        # Wait until all queued speech sentences are finished playing
        self._speech_queue.join()

    def stop(self):
        """Immediately stop all playing audio and clear the speech queue (supporting interruption)."""
        # Empty the queue
        while not self._speech_queue.empty():
            try:
                self._speech_queue.get_nowait()
                self._speech_queue.task_done()
            except queue.Empty:
                break
        # Stop active sounddevice playback
        import sounddevice as sd
        try:
            sd.stop()
        except Exception:
            pass
        if self.set_state_cb:
            self.set_state_cb("idle")

    def _speak_local_fallback(self, sentence: str):
        """Fallback to Windows built-in PowerShell SpeechSynthesizer if ElevenLabs fails."""
        import subprocess
        print(f"[Sound] ElevenLabs failed. Speaking locally: '{sentence}'")
        try:
            if self.set_state_cb:
                self.set_state_cb("speaking")
            # Escape single quotes for PowerShell
            escaped_text = sentence.replace("'", "''")
            cmd = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{escaped_text}')"
            subprocess.run(["powershell", "-Command", cmd], capture_output=True, timeout=12)
        except Exception as e:
            print(f"[Sound] Local fallback speech failed: {e}")

    def _speak_local_clone(self, sentence: str) -> bool:
        """Attempt to clone voice locally using documents/daughter.wav if present."""
        sample_path = Path("documents/daughter.wav")
        if not sample_path.exists():
            return False
            
        print(f"[Sound] Voice cloning active. Synthesizing '{sentence}' locally...")
        try:
            # Query local XTTS server (highly popular for low-latency local GPU cloning)
            import urllib.request
            import json
            
            payload = {
                "text": sentence,
                "language": "en",
                "speaker_wav": str(sample_path.resolve())
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                "http://localhost:8020/tts_to_audio", 
                data=data, 
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=12) as response:
                audio_bytes = response.read()
                
            with self._play_lock:
                self._play_mp3(audio_bytes)
            return True
        except Exception:
            # Fallback to local Bark transformers model if installed (can be slow without custom config)
            try:
                import torch
                from transformers import AutoProcessor, BarkModel
                
                # Check if package is fully loaded
                processor = AutoProcessor.from_pretrained("suno/bark-small")
                model = BarkModel.from_pretrained("suno/bark-small").to("cuda" if torch.cuda.is_available() else "cpu")
                
                inputs = processor(sentence, voice_preset="v2/en_speaker_6") # standard high quality
                audio_array = model.generate(**inputs.to(model.device))
                audio_array = audio_array.cpu().numpy().squeeze()
                
                import sounddevice as sd
                if self.set_state_cb:
                    self.set_state_cb("speaking")
                sd.play(audio_array, 24000)
                sd.wait()
                return True
            except Exception:
                pass
        return False

    def _speak_raw(self, sentence: str):
        # Intercept and run local voice cloning if documents/daughter.wav is configured
        if self._speak_local_clone(sentence):
            return

        try:
            audio_stream = self.client.text_to_speech.convert(
                voice_id=self.voice_id,
                model_id=self.model_id,
                text=sentence,
                output_format="mp3_44100_128",
            )
            audio_bytes = b"".join(audio_stream)
            with self._play_lock:
                self._play_mp3(audio_bytes)
        except Exception as e:
            print(f"[Sound] ElevenLabs API error: {e}")
            with self._play_lock:
                self._speak_local_fallback(sentence)

    def _play_mp3(self, data: bytes):
        # Requires ffmpeg on PATH (pydub uses it to decode mp3)
        import sounddevice as sd
        from pydub import AudioSegment
        try:
            seg = AudioSegment.from_file(io.BytesIO(data), format="mp3")
            # Natively play as int16 to maximize Windows device compatibility
            samples = np.array(seg.get_array_of_samples())
            if seg.sample_width == 2:
                samples = samples.astype(np.int16)
            else:
                samples = samples.astype(np.float32)
                samples /= 2 ** (8 * seg.sample_width - 1)

            if seg.channels == 2:
                samples = samples.reshape((-1, 2))

            # Resample dynamically if the device defaults to 48000 Hz and 44100 Hz is unsupported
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

            sd.play(samples, play_rate, device=self.output_device)
            sd.wait()
        except Exception as e:
            print(f"[Sound] Warning voice playback failed: {e}")
