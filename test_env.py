# test_env.py
from dotenv import load_dotenv
load_dotenv()

import os

print("=" * 50)
print("🔍 Environment Variables Check")
print("=" * 50)

api_key = os.getenv("OPENROUTER_API_KEY")
if api_key:
    # Show first and last 4 chars only (security)
    masked = api_key[:8] + "..." + api_key[-4:]
    print(f"✅ OPENROUTER_API_KEY: {masked}")
else:
    print("❌ OPENROUTER_API_KEY: NOT FOUND")

ollama_model = os.getenv("OLLAMA_MODEL", "tinyllama:latest")
print(f"✅ OLLAMA_MODEL: {ollama_model}")

print("=" * 50)