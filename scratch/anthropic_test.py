import os
import anthropic

def test_models():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        return
        
    client = anthropic.Anthropic(api_key=api_key)
    
    models = [
        "claude-opus-4-8",
        "claude-fable-5",
    ]
    
    print("Testing specific 2026 models...")
    print("-" * 50)
    
    for model in models:
        try:
            message = client.messages.create(
                model=model,
                max_tokens=10,
                messages=[{"role": "user", "content": "hi"}]
            )
            # Safe print to avoid UnicodeEncodeError in CMD
            text = message.content[0].text if hasattr(message.content[0], "text") else "No text attr"
            print(f"Model '{model}': SUCCESS (Text: '{text}')")
        except anthropic.NotFoundError:
            print(f"Model '{model}': 404 NOT FOUND")
        except Exception as e:
            print(f"Model '{model}': FAILED ({type(e).__name__})")

if __name__ == "__main__":
    test_models()
