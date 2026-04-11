import pandas as pd
from datasets import load_dataset
from src.preprocess import TextPreprocessor
from src.vectorizers import batch_vectorize
from src.models import NLPNET
from gensim.models import Word2Vec
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report

from tqdm import tqdm


def main():
    ds = load_dataset("ag_news")
    df_train = pd.DataFrame(ds["train"])  # type: ignore
    df_test = pd.DataFrame(ds["test"])  # type: ignore

    preprocessor = TextPreprocessor()
    df_train["cleaned"] = df_train["text"].apply(preprocessor.clean)
    df_test["cleaned"] = df_test["text"].apply(preprocessor.clean)

    sentences = [t.split() for t in df_train["cleaned"]]
    w2v = Word2Vec(sentences, vector_size=128, window=5, min_count=2)

    X_train = torch.FloatTensor(batch_vectorize(df_train["cleaned"], w2v))
    X_test = torch.FloatTensor(batch_vectorize(df_test["cleaned"], w2v))
    y_train = torch.LongTensor(df_train["label"].values.copy())    
    y_test = df_test["label"].values

    model = NLPNET(input_dim=128, hidden_dim=256, output_dim=4)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    epochs = 128
    losses = []
    pbar = tqdm(range(epochs))
    for epoch in pbar:
        optimizer.zero_grad()
        out = model(X_train)
        loss = criterion(out, y_train)
        loss.backward()
        optimizer.step()
        cur_loss = loss.item()
        losses.append(cur_loss)
        pbar.set_description(f"Epoch {epoch + 1}/{epochs}")
        pbar.set_postfix(loss=f"{cur_loss:.4f}")

    model.eval()
    with torch.no_grad():
        preds = torch.max(model(X_test), 1)[1].numpy()

    print(classification_report(y_test, preds))  # type: ignore


if __name__ == "__main__":
    main()
