"""
Optional: Fine-tune DistilBERT for spam classification and compare with classical ML.

Requires: pip install torch transformers datasets accelerate

Run after train.py: python optional_bert.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src.data_loader import load_raw_data


def main():
    try:
        import numpy as np
        import torch
        from datasets import Dataset
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import train_test_split
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError:
        print(
            "Install deep learning dependencies:\n"
            "  pip install torch transformers datasets accelerate\n"
            "Then run: python optional_bert.py"
        )
        return

    print("Loading data...")
    df = load_raw_data()
    label2id = {config.LABEL_HAM: 0, config.LABEL_SPAM: 1}
    id2label = {v: k for k, v in label2id.items()}
    df["label_id"] = df["label"].map(label2id)

    train_df, test_df = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=df["label"]
    )

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]])
    test_ds = Dataset.from_pandas(test_df[["text", "label_id"]])
    train_ds = train_ds.rename_column("label_id", "labels")
    test_ds = test_ds.rename_column("label_id", "labels")
    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, id2label=id2label, label2id=label2id
    )

    out_dir = config.MODELS_DIR / "distilbert_spam"
    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        report_to="none",
        seed=config.RANDOM_STATE,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, pos_label=1),
        }

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    print("Fine-tuning DistilBERT...")
    trainer.train()
    metrics = trainer.evaluate()
    print(f"DistilBERT test metrics: {metrics}")

    if config.METRICS_PATH.exists():
        import pandas as pd
        classical = pd.read_csv(config.METRICS_PATH)
        best_lr = classical[classical["model"].str.contains("Logistic", case=False)]
        if not best_lr.empty:
            lr_f1 = best_lr.iloc[0]["f1_score"]
            print(f"\nComparison:")
            print(f"  Logistic Regression F1: {lr_f1:.4f}")
            print(f"  DistilBERT F1:          {metrics.get('eval_f1', 0):.4f}")
            if metrics.get("eval_f1", 0) > lr_f1:
                print("  -> DistilBERT performs better on this split.")
            else:
                print("  -> Classical LR is competitive; faster inference & smaller footprint.")

    trainer.save_model(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    print(f"Saved to {out_dir / 'final'}")


if __name__ == "__main__":
    main()
