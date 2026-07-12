import os
import sys

def verify_setup():
    print("Verifying Multi-Model Setup...")
    print("-" * 50)
    
    # Check imports
    try:
        import openai
        print("openai package: IMPORTED SUCCESSFULLY")
    except ImportError as e:
        print(f"openai package: IMPORT ERROR ({e})")
        
    try:
        import google.generativeai as genai
        print("google-generativeai package: IMPORTED SUCCESSFULLY")
    except ImportError as e:
        print(f"google-generativeai package: IMPORT ERROR ({e})")
        
    print("-" * 50)
    
    # Check keys
    openai_key = os.environ.get("OPENAI_API_KEY")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    
    print(f"OPENAI_API_KEY:    {'PRESENT' if openai_key else 'MISSING'}")
    print(f"GEMINI_API_KEY:    {'PRESENT' if gemini_key else 'MISSING'}")
    print(f"ANTHROPIC_API_KEY: {'PRESENT' if anthropic_key else 'MISSING'}")

if __name__ == "__main__":
    verify_setup()
