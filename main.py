import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

from preprocess import preprocess
from recommender import recommend_verses
from ai_advisor import generate_guidance

nltk.download("vader_lexicon")

df = pd.read_csv("dataset/gita_clean_dataset.csv")

sia = SentimentIntensityAnalyzer()


def detect_emotion(text):

    text_lower = text.lower()

    if any(word in text_lower for word in ["lonely", "sad", "depressed", "hopeless", "tired"]):
        return "sadness"

    if any(word in text_lower for word in ["angry", "rage", "fight", "hate", "conflict"]):
        return "anger/conflict"

    if any(word in text_lower for word in ["confused", "doubt", "uncertain", "question"]):
        return "confusion/knowledge"

    if any(word in text_lower for word in ["anxious", "worried", "fear", "future", "stress"]):
        return "anxiety/guidance"

    if any(word in text_lower for word in ["god", "devotion", "spiritual", "pray", "faith"]):
        return "devotion"

    score = sia.polarity_scores(text)
    compound = score["compound"]

    if compound <= -0.5:
        return "sadness"
    elif compound <= -0.2:
        return "anger/conflict"
    elif compound >= 0.5:
        return "devotion"
    else:
        return "general guidance"


user_input = input("How are you feeling today? ")

clean_input = preprocess(user_input)

emotion = detect_emotion(user_input)

print("\nDetected Emotion:", emotion)

filtered_df = df[df["emotion_tag"] == emotion].reset_index(drop=True)

if filtered_df.empty:
    filtered_df = df.reset_index(drop=True)

results = recommend_verses(clean_input, filtered_df)

print("\nRecommended Verses:\n")

verse_text = ""

for _, row in results.iterrows():

    print(row["reference"])
    print('"' + row["text"] + '"')
    print()

    verse_text += f'{row["reference"]}: {row["text"]}\n'


advice = generate_guidance(user_input, verse_text)

print("\nAI Guidance:\n")
print(advice)