import asyncio
import json
import time
import urllib.request

async def call_ollama(model: str, system: str, prompt: str):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {"temperature": 0.0}
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request("http://localhost:11434/api/chat", data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    response = urllib.request.urlopen(req, timeout=12)
    res_content = response.read().decode("utf-8")
    res_json = json.loads(res_content)
    latency = time.time() - t0
    return res_json["message"]["content"], latency

async def main():
    system = "You are a helpful assistant."
    prompt = "Hello, how are you?"
    
    print("Testing with 'llama3.1' tag:")
    _, t1 = await call_ollama("llama3.1", system, prompt)
    print(f"Call 1 latency: {t1:.2f}s")
    _, t2 = await call_ollama("llama3.1", system, prompt)
    print(f"Call 2 latency: {t2:.2f}s")
    
    print("\nTesting with 'llama3.1:latest' tag:")
    _, t3 = await call_ollama("llama3.1:latest", system, prompt)
    print(f"Call 3 latency: {t3:.2f}s")
    _, t4 = await call_ollama("llama3.1:latest", system, prompt)
    print(f"Call 4 latency: {t4:.2f}s")

if __name__ == "__main__":
    asyncio.run(main())
