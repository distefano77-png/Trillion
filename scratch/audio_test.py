import sounddevice as sd
import numpy as np
import time
import yaml
from openwakeword.model import Model as OWWModel

def load_config() -> dict:
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def test_audio():
    cfg = load_config()
    print("Initializing openwakeword model...")
    model = OWWModel(
        wakeword_models=[cfg["wake_word_model"]],
        inference_framework="onnx",
    )
    
    print("\nListening to default input device for 10 seconds...")
    print("Please say 'Hey Jarvis' repeatedly to test...")
    print("-" * 50)
    
    sample_rate = 16000
    block_size = 1280
    
    def callback(indata, frames, t, status):
        if status:
            print(f"Status: {status}", flush=True)
        # Calculate volume metrics
        rms = np.sqrt(np.mean(indata.astype(np.float32)**2))
        max_val = np.max(np.abs(indata))
        
        # Predict wake word
        prediction = model.predict(indata.flatten())
        
        # Print info
        for name, score in prediction.items():
            if score > 0.05: # Only print scores above 0.05
                print(f"Volume RMS: {rms:.1f} | Max Amp: {max_val} | Wake word '{name}' score: {score:.3f}", flush=True)
            elif rms < 5.0 and max_val < 10:
                # If it's extremely quiet, warn about silence
                pass

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16",
                        blocksize=block_size, callback=callback):
        for i in range(10):
            time.sleep(1)
            print(f"  [Seconds elapsed: {i+1}/10]")

if __name__ == "__main__":
    test_audio()
