# src/data.py
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split

LABELS = ['Billing', 'Technical', 'Refund', 'Account', 'Other']

def load_csv_dataset(path: str, text_cols=('subject', 'body')):
    """Load CSV with columns: email_id (optional), subject, body, label."""
    df = pd.read_csv(path)
    df['label'] = df['label'].astype(str)
    df['text'] = df[text_cols[0]].fillna('') + '\n' + df[text_cols[1]].fillna('')
    ds = Dataset.from_pandas(df[['text', 'label']].rename(columns={'label': 'labels'}))
    return ds

def make_train_val_split(df_path: str, val_size=0.1, seed=42, out_train='data/train_split.csv', out_val='data/val_split.csv'):
    df = pd.read_csv(df_path)
    df['text'] = df['subject'].fillna('') + '\n' + df['body'].fillna('')
    train, val = train_test_split(df[['text', 'label']], test_size=val_size, stratify=df['label'], random_state=seed)
    train.to_csv(out_train, index=False)
    val.to_csv(out_val, index=False)
    print(f'Saved {out_train} and {out_val}')
