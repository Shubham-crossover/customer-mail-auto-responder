# src/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

from src.inference import EmailClassifier
from src.generator import generate_reply

MODEL_DIR = os.getenv('MODEL_DIR', 'distilbert-base-uncased')

app = FastAPI(title='Email Classifier + Auto-Responder')

class EmailIn(BaseModel):
    subject: str | None = ''
    body: str
    request_reply: bool = True

class EmailOut(BaseModel):
    label: str
    confidence: float
    draft_reply: str | None = None

classifier = None

@app.on_event('startup')
def load_resources():
    global classifier
    classifier = EmailClassifier(MODEL_DIR)

@app.post('/process_email', response_model=EmailOut)
def process_email(payload: EmailIn):
    global classifier
    if classifier is None:
        raise HTTPException(status_code=500, detail='Model not loaded')
    label, conf = classifier.predict(payload.subject or '', payload.body or '')
    draft = None
    if payload.request_reply:
        try:
            draft = generate_reply(payload.subject or '', payload.body or '', label)
        except Exception as e:
            draft = f'Error generating draft: {e}'
    return EmailOut(label=label, confidence=conf, draft_reply=draft)
