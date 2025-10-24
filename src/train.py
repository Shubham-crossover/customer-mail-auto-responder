# src/train.py
import os
import argparse
import numpy as np
from datasets import Dataset
from transformers import TrainingArguments, Trainer, AutoTokenizer, AutoModelForSequenceClassification
import evaluate
from src.data import load_csv_dataset, LABELS

metric = evaluate.load('accuracy')

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = metric.compute(predictions=preds, references=labels)
    return {'accuracy': acc['accuracy']}

def preprocess_function(examples, tokenizer, max_length=256):
    return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=max_length)

def map_labels(ds, label_list):
    label_to_id = {l: i for i, l in enumerate(label_list)}
    def _map(example):
        example['labels'] = label_to_id.get(example['labels'], len(label_list)-1)
        return example
    return ds.map(_map)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_file', type=str, required=True)
    parser.add_argument('--val_file', type=str, default=None)
    parser.add_argument('--model_name', type=str, default=os.getenv('HF_MODEL_NAME', 'bert-base-uncased'))
    parser.add_argument('--output_dir', type=str, default=os.getenv('MODEL_DIR', 'distilbert-base-uncased'))
    parser.add_argument('--num_train_epochs', type=int, default=3)
    parser.add_argument('--per_device_train_batch_size', type=int, default=16)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    args = parser.parse_args()

    # Load datasets
    train_ds = load_csv_dataset(args.train_file)
    if args.val_file:
        val_ds = load_csv_dataset(args.val_file)
    else:
        split = train_ds.train_test_split(test_size=0.1, stratify_by_column='labels')
        train_ds = split['train']
        val_ds = split['test']

    label_list = LABELS
    train_ds = map_labels(train_ds, label_list)
    val_ds = map_labels(val_ds, label_list)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_ds = train_ds.map(lambda x: preprocess_function(x, tokenizer), batched=True)
    val_ds = val_ds.map(lambda x: preprocess_function(x, tokenizer), batched=True)

    train_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    val_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=len(label_list))

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=32,
        learning_rate=args.learning_rate,
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        save_total_limit=3,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print('Training finished. Model saved to', args.output_dir)

if __name__ == '__main__':
    main()
