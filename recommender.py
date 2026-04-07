from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

def recommend_verses(user_input, df):

    verse_embeddings = model.encode(df["text"])
    query_embedding = model.encode([user_input])

    scores = cosine_similarity(query_embedding, verse_embeddings)

    top_indices = scores.argsort()[0][-20:][::-1]

    results = df.iloc[top_indices]

    results = results.drop_duplicates(subset="reference")

    results = results.head(3)

    return results