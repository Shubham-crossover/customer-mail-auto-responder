# src/generator.py
import os
import openai
from dotenv import load_dotenv

load_dotenv()
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

PROMPT_TEMPLATE = (
    "You are an assistant that drafts polite, concise customer support replies.\n\n"
    "Context: The customer's email is below. The predicted category is: {category}.\n"
    "Goal: Produce a helpful draft reply. Keep it friendly, concise (max 220 words), and include next steps if applicable. "
    "Do not hallucinate facts — if necessary, ask for more info.\n\n"
    "Email:\nSubject: {subject}\nBody: {body}\n\nDraft reply:\n"
)

def generate_reply(subject: str, body: str, category: str, temperature: float = 0.2, model: str = 'gpt-3.5-turbo') -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError('OPENAI_API_KEY not set in environment')
    prompt = PROMPT_TEMPLATE.format(category=category, subject=subject or '', body=body or '')
    response = openai.ChatCompletion.create(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=temperature,
        max_tokens=400,
        n=1,
    )
    text = response['choices'][0]['message']['content'].strip()
    return text

if __name__ == '__main__':
    print(generate_reply('Payment issue', 'I see a wrong charge on my card', 'Billing'))
