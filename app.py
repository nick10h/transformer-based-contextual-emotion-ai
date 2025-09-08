import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import matplotlib.pyplot as plt
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download NLTK sentiment lexicon (only once)
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

# Load model & tokenizer
model_path = "./fine_tuned_meld_multilabel"
model = AutoModelForSequenceClassification.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Labels
sentiment_labels = ["negative", "neutral", "positive"]
emotion_labels = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
all_labels = sentiment_labels + emotion_labels

def predict_labels_and_attention(text):
    model.eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, return_attention_mask=True)
    
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
        logits = outputs.logits
        probs = torch.sigmoid(logits).squeeze().numpy()
        attentions = outputs.attentions  # Tuple: (layer, batch, head, seq_len, seq_len)

    # Use attention from the last layer and average over heads
    last_layer_attention = attentions[-1][0]  # shape: (heads, seq_len, seq_len)
    avg_attention = last_layer_attention.mean(dim=0)  # shape: (seq_len, seq_len)
    
    # Get attention paid *to* each token by [CLS] (first token)
    cls_attention = avg_attention[0]  # shape: (seq_len,)
    
    # Decode tokens and filter out special ones
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    word_attention = []
    for token, score in zip(tokens, cls_attention):
        if token not in tokenizer.all_special_tokens:
            word_attention.append((token, score.item()))
    
    return probs, word_attention


def plot_pie_chart(labels, scores, title):
    fig, ax = plt.subplots()
    ax.pie(scores, labels=labels, autopct='%1.1f%%', startangle=90)
    ax.axis('equal')
    st.pyplot(fig)

def highlight_words_attention(word_attention):
    scores = np.array([score for _, score in word_attention])
    min_score, max_score = scores.min(), scores.max()
    threshold_high = np.percentile(scores, 85)
    threshold_med = np.percentile(scores, 60)

    highlighted = ""
    for word, score in word_attention:
        # Clean ## tokens (WordPiece tokens)
        clean_word = word.replace("##", "")
        if score >= threshold_high:
            highlighted += f"🔴 **{clean_word}** "
        elif score >= threshold_med:
            highlighted += f"🟡 **{clean_word}** "
        else:
            highlighted += f"⚪ {clean_word} "
    return highlighted.strip()


# Streamlit UI
st.set_page_config(page_title="MELD Multi-Label Classifier", layout="centered")
st.title("🧠 MELD Multi-Label Emotion & Sentiment Classifier")

input_text = st.text_area("Enter an utterance:", height=150)

if st.button("Predict"):
    if input_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        with st.spinner("Classifying..."):
            probs, word_attention = predict_labels_and_attention(input_text)
            sentiment_probs = probs[:len(sentiment_labels)]
            emotion_probs = probs[len(sentiment_labels):]

            # Pie Charts
            st.subheader("📊 Sentiment Distribution")
            plot_pie_chart(sentiment_labels, sentiment_probs, "Sentiment")

            st.subheader("🎭 Emotion Distribution")
            plot_pie_chart(emotion_labels, emotion_probs, "Emotion")

            # Attention-based Highlighted Words
            st.subheader("🧠 Attention-based Highlighting")
            st.markdown(highlight_words_attention(word_attention))

