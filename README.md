# Customer Email Classifier + Auto-Responder

1. Copy .env.example to .env and set OPENAI_API_KEY.
2. Create venv and install: pip install -r requirements.txt
3. Prepare data/train.csv with columns: email_id (optional), subject, body, label
4. (Optional) create train/val split using src/data.make_train_val_split
5. Train:
   python src/train.py --train_file data/train.csv --output_dir checkpoints/email-classifier
6. Run API:
   export MODEL_DIR=checkpoints/email-classifier
   uvicorn src.app:app --reload --port 8000
7. POST to /process_email with JSON:
   { "subject": "...", "body": "...", "request_reply": true }
