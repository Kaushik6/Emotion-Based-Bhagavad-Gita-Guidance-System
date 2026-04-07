import html
import os
import pandas as pd
import nltk
import re
import streamlit as st

from nltk.sentiment import SentimentIntensityAnalyzer

from ai_advisor import generate_guidance, generate_sanskrit_batch
from preprocess import preprocess
from recommender import recommend_verses


nltk.download("vader_lexicon")

st.set_page_config(
    page_title="Gita Emotional Guide",
    page_icon="🕉️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(120, 119, 198, 0.14), transparent 28%),
            radial-gradient(circle at top right, rgba(56, 189, 248, 0.10), transparent 26%),
            linear-gradient(180deg, #0f1117 0%, #171923 100%);
        color: #e5e7eb;
    }

    .main .block-container {
        max-width: 880px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero-card {
        background: linear-gradient(135deg, rgba(27, 31, 42, 0.96) 0%, rgba(20, 24, 34, 0.98) 100%);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 24px;
        padding: 1.75rem 1.5rem;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.28);
        margin-bottom: 1.25rem;
    }

    .hero-kicker {
        color: #94a3b8;
        font-size: 0.9rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }

    .hero-title {
        color: #f8fafc;
        font-size: 2.2rem;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 0.5rem;
    }

    .hero-copy {
        color: #cbd5e1;
        font-size: 1rem;
        line-height: 1.7;
        margin: 0;
    }

    .section-label {
        color: #a5b4fc;
        font-size: 0.92rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin: 1.2rem 0 0.6rem 0;
    }

    .emotion-pill {
        display: inline-block;
        background: rgba(99, 102, 241, 0.14);
        color: #dbe4ff;
        border: 1px solid rgba(129, 140, 248, 0.24);
        border-radius: 999px;
        padding: 0.45rem 0.9rem;
        font-weight: 700;
        margin-top: 0.35rem;
        margin-bottom: 0.5rem;
    }

    div[data-testid="stTextInput"] input {
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.18);
        background: rgba(25, 28, 39, 0.96);
        color: #e5e7eb;
        padding: 0.85rem 1rem;
    }

    div[data-testid="stTextInput"] input:focus {
        border-color: #818cf8;
        box-shadow: 0 0 0 1px #818cf8;
    }

    .stButton > button {
        width: 100%;
        border-radius: 14px;
        border: none;
        background: linear-gradient(135deg, #4f46e5 0%, #3730a3 100%);
        color: white;
        font-weight: 700;
        padding: 0.85rem 1rem;
        box-shadow: 0 12px 24px rgba(55, 48, 163, 0.28);
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #4338ca 0%, #312e81 100%);
        color: white;
    }

    .verse-card {
        background: rgba(23, 26, 36, 0.96);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 22px;
        padding: 1.25rem 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.24);
    }

    .verse-title {
        color: #c4b5fd;
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: 0.9rem;
    }

    .meta-label {
        color: #93c5fd;
        font-size: 0.95rem;
        font-weight: 800;
        margin-top: 0.8rem;
        margin-bottom: 0.2rem;
    }

    .sanskrit-block {
        color: #f8fafc;
        background: rgba(37, 42, 56, 0.92);
        border-radius: 14px;
        padding: 0.95rem 1rem;
        font-size: 1.15rem;
        line-height: 1.9;
        white-space: pre-wrap;
    }

    .translit-block {
        color: #cbd5e1;
        background: rgba(28, 33, 45, 0.94);
        border-radius: 14px;
        padding: 0.9rem 1rem;
        font-size: 1rem;
        line-height: 1.8;
        font-style: italic;
        white-space: pre-wrap;
    }

    .meaning-block {
        color: #d1d5db;
        line-height: 1.8;
        font-size: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

df = pd.read_csv("dataset/gita_clean_dataset.csv")
sia = SentimentIntensityAnalyzer()
has_gemini_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-kicker">Spiritual Companion</div>
        <div class="hero-title">🕉️ Bhagavad Gita Emotional Guidance</div>
        <p class="hero-copy">
            Share how you feel, and the app will suggest relevant Bhagavad Gita verses
            with Sanskrit, transliteration, meaning, and a short AI reflection.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not has_gemini_key:
    st.warning(
        "Gemini API key not found. Sanskrit/transliteration and AI guidance may not appear until you set "
        "`GEMINI_API_KEY` or `GOOGLE_API_KEY`."
    )


def detect_emotion(text):
    text_lower = text.lower()

    if any(word in text_lower for word in ["lonely", "sad", "depressed"]):
        return "sadness"

    if any(word in text_lower for word in ["angry", "fight", "hate"]):
        return "anger/conflict"

    if any(word in text_lower for word in ["confused", "doubt"]):
        return "confusion/knowledge"

    if any(word in text_lower for word in ["anxious", "worried", "fear"]):
        return "anxiety/guidance"

    if any(word in text_lower for word in ["god", "devotion", "pray"]):
        return "devotion"

    score = sia.polarity_scores(text)
    compound = score["compound"]

    if compound <= -0.5:
        return "sadness"
    if compound <= -0.2:
        return "anger/conflict"
    if compound >= 0.5:
        return "devotion"
    return "general guidance"


def force_clean(text):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"Verse\s+\d+\s*:\s*", "", text)
    text = re.sub(r"\b\d+\.\d+\b", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def format_sanskrit(text):
    if not text:
        return "Sanskrit not available"

    text = force_clean(text)
    text = text.replace("॥", "॥\n")
    text = text.replace("।", "।\n")
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line and not re.fullmatch(r"[\d\s।॥]+", line)]
    text = "\n".join(lines)
    return text.strip()


def format_transliteration(text):
    if not text:
        return ""

    text = force_clean(text)
    text = text.replace("||", "||\n")
    text = text.replace("|", "|\n")
    lines = [line.strip() for line in text.splitlines()]
    lines = [
        line
        for line in lines
        if line
        and not re.fullmatch(r"\d+", line)
        and line not in {"|", "||"}
    ]
    text = "\n".join(lines)
    return text.strip()


def safe_html_text(text):
    return html.escape(text).replace("\n", "<br>")


st.markdown('<div class="section-label">How Are You Feeling?</div>', unsafe_allow_html=True)
user_input = st.text_input(
    "How are you feeling today?",
    placeholder="Example: I feel anxious about my future and need clarity.",
    label_visibility="collapsed",
)

if st.button("✨ Get Guidance", use_container_width=True):
    with st.spinner("Finding wisdom from the Bhagavad Gita..."):
        clean_input = preprocess(user_input)
        emotion = detect_emotion(user_input)

        st.markdown('<div class="section-label">Detected Emotion</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="emotion-pill">🌼 {html.escape(emotion.title())}</div>',
            unsafe_allow_html=True,
        )

        filtered_df = df[df["emotion_tag"] == emotion].reset_index(drop=True)
        if filtered_df.empty:
            filtered_df = df.reset_index(drop=True)

        results = recommend_verses(clean_input, filtered_df)

        verse_list = []
        for _, row in results.iterrows():
            ref = row["reference"].split()[-1]
            chapter, verse = ref.split(".")
            verse_list.append({"chapter": chapter, "verse": verse})

        sanskrit_list = generate_sanskrit_batch(verse_list)

        st.markdown('<div class="section-label">Recommended Verses</div>', unsafe_allow_html=True)

        verse_text = ""

        for idx, (_, row) in enumerate(results.iterrows()):
            raw_sanskrit, raw_translit = sanskrit_list[idx] if idx < len(sanskrit_list) else ("", "")

            sanskrit = format_sanskrit(raw_sanskrit)
            translit = format_transliteration(raw_translit)
            meaning = force_clean(str(row["text"]))

            st.markdown(
                f"""
                <div class="verse-card">
                    <div class="verse-title">🟣 {html.escape(row['reference'])}</div>
                    <div class="meta-label">🕉️ Sanskrit</div>
                    <div class="sanskrit-block">{safe_html_text(sanskrit)}</div>
                    <div class="meta-label">📘 Transliteration (saṃskṛtam)</div>
                    <div class="translit-block">{safe_html_text(translit or "Not available")}</div>
                    <div class="meta-label">💡 Meaning</div>
                    <div class="meaning-block">{safe_html_text(meaning)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            verse_text += f"{row['reference']}: {meaning}\n"

        st.markdown('<div class="section-label">AI Guidance</div>', unsafe_allow_html=True)

        with st.spinner("Generating spiritual guidance from AI..."):
            advice = generate_guidance(user_input, verse_text)

        if advice:
            st.success("Guidance generated!")
            st.info(advice)
        else:
            st.error(
                "AI guidance could not be generated. Check your Gemini API key, quota, and internet connection."
            )
