# src/utils.py
import re

def clean_text(s: str) -> str:
    if not s:
        return ''
    s = re.sub(r'\s+', ' ', s).strip()
    return s
