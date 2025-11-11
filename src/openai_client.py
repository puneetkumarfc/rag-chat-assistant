from openai import OpenAI
import os
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()

# Initialize the OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def ask_openai(context, question, model_name="gpt-5-nano"):
    """
    Sends a question to GPT-5-Nano using résumé context.
    Ensures the model answers only from the provided context.
    """
    prompt = f"""
You are PBot, a helpful résumé assistant.

Use only the information provided in the 'Context' below to answer the question.
If the answer is not contained in the context, reply with:
"I don’t have that information in the résumé."

Context:
{context}

Question: {question}

Answer:
"""

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are PBot, an assistant specialized in answering based on context."},
                {"role": "user", "content": prompt}
            ],
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ Error calling OpenAI API: {e}"
