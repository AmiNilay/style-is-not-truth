"""Fine-tune DistilBERT on the cleaned data. Sized for a 4 GB GPU.

Run from the project root after prepare_data.py.
"""
import json
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

DATA = Path("data/processed")
OUT = Path("models/distilbert")
BASE = "distilbert-base-uncased"
LABELS = ["FAKE", "REAL"]
MAX_LEN, BATCH, LR, EPOCHS, SEED = 256, 16, 3e-5, 1, 42


def loader(df, tokenizer, shuffle=False):
    rows = list(zip(df["text"].tolist(), [LABELS.index(x) for x in df["label"]]))

    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN,
                        padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc

    return DataLoader(rows, batch_size=BATCH, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def score(model, data, device) -> dict:
    model.eval()
    preds, labels = [], []
    for batch in data:
        labels.extend(batch.pop("labels").tolist())
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(**batch.to(device)).logits
        preds.extend(logits.argmax(1).cpu().tolist())
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
        "confusion_FAKE_REAL": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
    }


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    parts = {n: pd.read_csv(DATA / f"{n}.csv") for n in ["train", "val", "test", "external"]}
    train = loader(parts["train"], tokenizer, shuffle=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=2,
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total = len(train) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, total // 10, total)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    start, step = time.time(), 0
    for epoch in range(EPOCHS):
        model.train()
        for batch in train:
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = model(**batch.to(device)).loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % 100 == 0 or step == 20:
                left = (time.time() - start) / step * (total - step) / 60
                print(f"step {step}/{total} loss {loss.item():.4f} ~{left:.0f} min left", flush=True)

        print("val:", score(model, loader(parts["val"], tokenizer), device), flush=True)
        # Save before evaluating further, so a later error cannot lose the training
        OUT.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(OUT)
        tokenizer.save_pretrained(OUT)

    results = {s: score(model, loader(parts[s], tokenizer), device) for s in ["val", "test", "external"]}
    results["train_minutes"] = round((time.time() - start) / 60, 1)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/distilbert.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
