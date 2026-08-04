"""
Lists all Gemini models available for your API key.

Usage:
    python list_models.py
"""
from google import genai
from src.config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)

print(f"{'MODEL NAME':<50} {'SUPPORTED ACTIONS'}")
print("-" * 80)

for model in client.models.list():
    actions = ", ".join(model.supported_actions) if model.supported_actions else "N/A"
    print(f"{model.name:<50} {actions}")

print("-" * 80)
