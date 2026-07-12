import sounddevice as sd

def check_rates():
    print("Checking Default Output Device Properties...")
    print("-" * 50)
    try:
        device_info = sd.query_devices(kind='output')
        print(f"Device Name: {device_info['name']}")
        print(f"Default Sample Rate: {device_info['default_samplerate']} Hz")
        print(f"Max Output Channels: {device_info['max_output_channels']}")
        
        rates = [22050, 32000, 44100, 48000, 96000]
        print("\nTesting sample rates compatibility (with float32 / int16):")
        for rate in rates:
            for dtype in ['float32', 'int16']:
                try:
                    sd.check_output_settings(samplerate=rate, dtype=dtype)
                    print(f"  Rate {rate:5d} Hz ({dtype:7s}): SUPPORTED")
                except Exception as e:
                    print(f"  Rate {rate:5d} Hz ({dtype:7s}): UNSUPPORTED ({type(e).__name__})")
    except Exception as e:
        print(f"Error querying output device: {e}")

if __name__ == "__main__":
    check_rates()
