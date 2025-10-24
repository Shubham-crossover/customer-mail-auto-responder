# src/model.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

def get_tokenizer(model_name: str):
    return AutoTokenizer.from_pretrained(model_name)

def get_model(model_name: str, num_labels: int):
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

def save_model(model, tokenizer, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
