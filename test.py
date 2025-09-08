# Load fine-tuned model for inference
from transformers import pipeline

# Load the fine-tuned model
sentiment_pipeline = pipeline("sentiment-analysis", model="./fine_tuned_meld_model")

# Define label mapping
label_map = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive"
}

# Test sample texts
texts = ["Not happy", "I am feeling nervous beacause I have interview tomorrow", "It's just okay, nothing special."]
results = sentiment_pipeline(texts)

# Print results with human-readable labels
for text, result in zip(texts, results):
    sentiment = label_map.get(result['label'], "Unknown")  # Map label to sentiment
    print(f"Text: {text} | Sentiment: {sentiment} | Confidence: {result['score']:.4f}")
