import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    # Paths
    fake_path = os.path.join("data", "Fake.csv")
    true_path = os.path.join("data", "True.csv")

    # 1. Load Data
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    # 2. Label Data
    fake_df["label"] = "FAKE"
    true_df["label"] = "REAL"

    # 3. Merge & Shuffle
    df = pd.concat([fake_df, true_df], axis=0)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # 4. Clean
    if "text" not in df.columns:
        raise ValueError("Dataset must contain a 'text' column.")
    df = df.dropna(subset=["text", "label"])

    # Features and labels
    X = df["text"]
    y = df["label"]

    # 5. Train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, ngram_range=(1,2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    # Evaluate
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.2f}")

    # Confusion matrix visualization
    cm = confusion_matrix(y_test, y_pred, labels=["FAKE", "REAL"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["FAKE","REAL"], yticklabels=["FAKE","REAL"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # 6. Save
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, os.path.join("models", "model.pkl"))
    joblib.dump(vectorizer, os.path.join("models", "vectorizer.pkl"))

    print("✅ Model and vectorizer saved in 'models/' folder.")

if __name__ == "__main__":
    main()