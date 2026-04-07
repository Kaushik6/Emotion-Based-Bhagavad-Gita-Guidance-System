import os
from dotenv import load_dotenv

load_dotenv()
import google.generativeai as genai


MODEL_NAME = "gemini-2.5-flash"


def get_model():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing Gemini API key. Set GEMINI_API_KEY or GOOGLE_API_KEY before running the app."
        )

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(MODEL_NAME)


def generate_guidance(user_input, verses):
    prompt = f"""
    A user is feeling: {user_input}

    These Bhagavad Gita verses were recommended:

    {verses}

    Write a short paragraph (4-5 sentences maximum) explaining how these verses
    provide guidance and emotional support. Do not use bullet points or headings.
    """

    try:
        model = get_model()
        response = model.generate_content(prompt)
        if response and getattr(response, "text", None):
            return response.text.strip()
        return None
    except Exception as e:
        print("Gemini Guidance Error:", e)
        return None


def generate_sanskrit_batch(verses):
    prompt = "Provide Bhagavad Gita verses.\n\n"

    for v in verses:
        prompt += f"{v['chapter']}.{v['verse']}\n"

    prompt += """
STRICT RULES:
- Output ONLY plain text
- DO NOT use HTML tags like <p>, <div>
- DO NOT use styles
- DO NOT write 'Verse 1'
- DO NOT add explanation
- Use EXACT format:

Sanskrit: ...
Transliteration: ...
###
Sanskrit: ...
Transliteration: ...
"""

    try:
        model = get_model()
        response = model.generate_content(prompt)

        if response and getattr(response, "text", None):
            blocks = response.text.split("###")
            result = []

            for block in blocks:
                if "Sanskrit:" in block and "Transliteration:" in block:
                    parts = block.split("Transliteration:", 1)
                    sanskrit = parts[0].replace("Sanskrit:", "").strip()
                    translit = parts[1].strip()
                    result.append((sanskrit, translit))

            return result

        return []
    except Exception as e:
        print("Gemini Sanskrit Batch Error:", e)
        return []
