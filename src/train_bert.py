import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import joblib

# Custom Dataset
class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label, dtype=torch.long)
        }

def main():
    # Paths
    fake_path = os.path.join("data", "Fake.csv")
    true_path = os.path.join("data", "True.csv")
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)

    # 1. Load Data
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # Add labels
    fake_df["label"] = "FAKE"
    true_df["label"] = "REAL"

    # Concatenate
    df = pd.concat([fake_df, true_df], axis=0).reset_index(drop=True)

    # Ensure required columns
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV files must contain a 'text' column")

    texts = df["text"].tolist()
    labels = df["label"].tolist()

    # Encode labels
    le = LabelEncoder()
    labels = le.fit_transform(labels)

    # 2. Tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

    # 3. Dataset & DataLoader
    dataset = NewsDataset(texts, labels, tokenizer)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    # 4. Model
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=len(le.classes_)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 5. Training
    optimizer = AdamW(model.parameters(), lr=5e-5)

    model.train()
    for epoch in range(1):  # 1 epoch for demo
        loop = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        for batch in loop:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            loop.set_postfix(loss=loss.item())

    # 6. Evaluation (quick check on training set for demo)
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].cpu().numpy()

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits.cpu().numpy()
            preds = logits.argmax(axis=1)

            all_preds.extend(preds)
            all_labels.extend(labels)

    acc = accuracy_score(all_labels, all_preds)
    print(f"✅ DistilBERT Accuracy (demo eval): {acc:.2f}")
    print(classification_report(all_labels, all_preds, target_names=le.classes_))

    # 7. Save model, tokenizer, and label encoder
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    joblib.dump(le, os.path.join(model_dir, "label_encoder.pkl"))

    print("✅ DistilBERT model, tokenizer, and label encoder saved in 'models/'")

if __name__ == "__main__":
    main()