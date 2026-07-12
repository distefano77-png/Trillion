import os
import yaml
import sys

def test_models():
    # Load config.yaml to get keys
    config_path = "C:/jarvis/config.yaml"
    if not os.path.exists(config_path):
        print(f"Error: Config not found at {config_path}")
        return
        
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
        
    openai_key = cfg.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")
    gemini_key = cfg.get("gemini_api_key") or os.environ.get("GEMINI_API_KEY")
    
    print("Testing 2026 flagship OpenAI & Gemini models...")
    print("-" * 50)
    print(f"OpenAI Key: {'CONFIGURED' if openai_key else 'NOT CONFIGURED'}")
    print(f"Gemini Key: {'CONFIGURED' if gemini_key else 'NOT CONFIGURED'}")
    print("-" * 50)
    
    if openai_key:
        try:
            import openai
            client = openai.OpenAI(api_key=openai_key)
            # Try to query available models
            try:
                models_list = client.models.list()
                print("Available OpenAI Models:")
                for m in sorted([m.id for m in models_list.data]):
                    if any(x in m for x in ["o1", "o3", "gpt-4", "gpt-4.5"]):
                        print(f"  - {m}")
            except Exception as e:
                print(f"Could not list OpenAI models: {e}")
        except ImportError:
            print("openai package not installed.")
            
    if gemini_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key)
            try:
                print("Available Gemini Models:")
                for m in genai.list_models():
                    print(f"  - {m.name} (supports: {m.supported_generation_methods})")
            except Exception as e:
                print(f"Could not list Gemini models: {e}")
        except ImportError:
            print("google-generativeai package not installed.")

if __name__ == "__main__":
    test_models()
