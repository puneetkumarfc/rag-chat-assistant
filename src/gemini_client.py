import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load .env file where your GEMINI_API_KEY is stored
load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def ask_gemini(context, question, model_name="gemini-2.5-flash"):
    """
    Sends résumé context and a question to the Gemini model.
    Answers only using the provided context.
    """
    prompt = f"""
You are PBot, a résumé assistant.
Use only the information in the context below to answer accurately.
If the context does not contain the answer, reply with:
"I don’t have that information in the résumé."

Context:
{context}

Question: {question}

Answer:
"""
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"⚠️ Error calling Gemini API: {e}"
