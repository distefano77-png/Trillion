import sounddevice as sd
import numpy as np
import threading
import time
import queue

def test_device(device_id, samplerate, channels):
    try:
        # We record a tiny block
        q = queue.Queue()
        def callback(indata, frames, t, status):
            q.put(indata.copy())
            
        with sd.InputStream(device=device_id, samplerate=samplerate, channels=channels, 
                            dtype="int16", blocksize=1280, callback=callback):
            time.sleep(0.5)
            
        # If we got here, it did not hang!
        chunks = []
        while not q.empty():
            chunks.append(q.get())
        if chunks:
            audio = np.concatenate(chunks)
            max_amp = np.max(np.abs(audio))
            return True, f"Success (Max Amp: {max_amp})"
        else:
            return True, "Success but no data callback received"
    except Exception as e:
        return False, f"Failed: {e}"

def worker(device_id, samplerate, channels, result_dict):
    success, msg = test_device(device_id, samplerate, channels)
    result_dict["success"] = success
    result_dict["msg"] = msg

def run_tests():
    devices = sd.query_devices()
    input_devices = []
    for idx, d in enumerate(devices):
        if d['max_input_channels'] > 0:
            input_devices.append((idx, d))
            
    print(f"Found {len(input_devices)} input devices. Starting timeout tests...\n")
    
    working_devices = []
    
    for idx, d in input_devices:
        name = d['name']
        hostapi_name = sd.query_hostapis(d['hostapi'])['name']
        print(f"Testing Device #{idx}: '{name}' ({hostapi_name})")
        
        # Test channels=1 and channels=2
        for channels in [1, 2]:
            result = {"success": False, "msg": "HUNG (timeout)"}
            t = threading.Thread(target=worker, args=(idx, 16000, channels, result), daemon=True)
            t.start()
            t.join(timeout=1.5)
            
            if "HUNG" in result["msg"]:
                print(f"  -> Channels {channels}: HUNG")
            else:
                status_str = "OK" if result["success"] else "FAIL"
                print(f"  -> Channels {channels}: {status_str} ({result['msg']})")
                if result["success"]:
                    working_devices.append({
                        "device_id": idx,
                        "channels": channels,
                        "name": name,
                        "hostapi": hostapi_name,
                        "msg": result["msg"]
                    })
                    
    print("\n" + "="*50)
    print("SUMMARY OF WORKING DEVICES:")
    for wd in working_devices:
        print(f"Device ID: {wd['device_id']} | Name: {wd['name']} ({wd['hostapi']}) | Channels: {wd['channels']} | {wd['msg']}")
    print("="*50)

if __name__ == "__main__":
    run_tests()
