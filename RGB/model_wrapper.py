# import os
# from dotenv import load_dotenv
# from groq import Groq

# load_dotenv()
# GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# groq_client = Groq(api_key=GROQ_API_KEY)

# class LLMModel:
#     def __init__(self, model_id):
#         self.model_id = model_id

#     def generate_answer(self, query):
#         response = groq_client.chat.completions.create(
#             model=self.model_id,
#             messages=[{"role": "user", "content": query}]
#         )
#         return response.choices[0].message.content.strip()

import os
import random
from dotenv import load_dotenv
from groq import Groq

# Load and parse comma-separated GROQ API keys from .env
load_dotenv()
GROQ_API_KEY = [key.strip() for key in os.getenv("GROQ_API_KEY", "").split(",") if key.strip()]
assert GROQ_API_KEY, "No GROQ_API_KEY found in .env file."

class LLMModel:
    def __init__(self, model_id):
        self.model_id = model_id

    def generate_answer(self, query):
        # Randomly select a key on each call (rotation per request)
        api_key = random.choice(GROQ_API_KEY)
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": query}]
        )
        return response.choices[0].message.content.strip()