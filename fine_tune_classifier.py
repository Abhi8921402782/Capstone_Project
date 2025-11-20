import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch
import numpy as np

def load_data(path):
    df = pd.read_csv(path)
    label_cols = ['request_help','medical_help','shelter','infrastructure_damage','offer_help']
    for c in label_cols:
        if c not in df.columns:
            df[c] = 0
    texts = df['message'].fillna('').tolist()
    labels = df[label_cols].values.astype(int).tolist()
    return texts, labels, label_cols

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='distilbert-base-uncased')
    parser.add_argument('--output_dir', type=str, default='models/disaster-clf')
    args = parser.parse_args()

    texts, labels, label_cols = load_data(args.data)
    x_train, x_val, y_train, y_val = train_test_split(texts, labels, test_size=0.1, random_state=42)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, problem_type='multi_label_classification', num_labels=len(label_cols))

    def preprocess(texts, labels):
        enc = tokenizer(texts, truncation=True, padding='max_length', max_length=128)
        enc['labels'] = labels
        return enc

    train_enc = preprocess(x_train, y_train)
    val_enc = preprocess(x_val, y_val)

    import datasets
    train_ds = datasets.Dataset.from_dict(train_enc)
    val_ds = datasets.Dataset.from_dict(val_enc)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        logging_steps=50,
        learning_rate=2e-5,
        weight_decay=0.01,
        push_to_hub=False,
        fp16=False
    )
    def compute_metrics(p):
        preds = (p.predictions >= 0).astype(int) if isinstance(p.predictions, tuple) else (p.predictions>0).astype(int)
        labels = p.label_ids
        from sklearn.metrics import f1_score, precision_score, recall_score
        return {
            'micro_f1': f1_score(labels, preds, average='micro'),
            'micro_precision': precision_score(labels, preds, average='micro', zero_division=0),
            'micro_recall': recall_score(labels, preds, average='micro', zero_division=0)
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics
    )
    trainer.train()
    trainer.save_model(args.output_dir)

if __name__ == '__main__':
    main()
