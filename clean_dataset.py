import pandas as pd

df = pd.read_csv("dataset/gita_recommender_dataset_with_emotion.csv")

df = df[df["text"].str.len() > 10]

df = df[~df["text"].str.match(r'^\d+$')]

df = df.dropna()

df = df.reset_index(drop=True)

df.to_csv("dataset/gita_clean_dataset.csv", index=False)

print("Dataset cleaned successfully!")