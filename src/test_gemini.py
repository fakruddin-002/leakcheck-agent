import os

from dotenv import load_dotenv
from google import genai

# 1. Read secret settings from .env into temporary memory
load_dotenv()

# 2. Stop early with a clear message if the key is missing
if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY is missing! Check your .env file.")

# 3. Grab the model name from .env (defaults to gemini-3.1-flash-lite)
model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")

# 4. Connect to Gemini (it automatically detects GEMINI_API_KEY)
client = genai.Client()

# 5. Send one test question using the Interactions API
interaction = client.interactions.create(
    model=model_name,
    input="In one simple sentence, what is data leakage in machine learning?",
    store=False,
)

# 6. Print the model name and Gemini's reply
print(f"Using model: {model_name}")
print(interaction.output_text)