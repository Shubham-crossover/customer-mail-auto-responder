# src/inference.py
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
from typing import Tuple

LABELS = ['Billing', 'Technical', 'Refund', 'Account', 'Other']

class EmailClassifier:
    def __init__(self, model_dir: str, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, subject: str, body: str, max_length=256) -> Tuple[str, float]:
        text = (subject or '') + '\n' + (body or '')
        enc = self.tokenizer(text, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt')
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            outputs = self.model(**enc)
            logits = outputs.logits.cpu().numpy()[0]
            probs = self._softmax(logits)
            idx = int(np.argmax(probs))
            label = LABELS[idx]
            conf = float(probs[idx])
        return label, conf

    @staticmethod
    def _softmax(x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

if __name__ == '__main__':
    cl = EmailClassifier('distilbert-base-uncased')
    label, conf = cl.predict('Invoice issue', 'I was charged twice this month')
    print(label, conf)
