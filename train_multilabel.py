import pandas as pd
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset

# Load MELD dataset (adjust path accordingly)
train_df = pd.read_csv("MELD/train_sent_emo.csv")
test_df = pd.read_csv("MELD/dev_sent_emo.csv")

# Get unique emotions and sentiments
sentiment_labels = ["negative", "neutral", "positive"]
emotion_labels = train_df["Emotion"].unique().tolist()  # Extract emotions

# Convert Sentiment & Emotion to Multi-Label Format
sentiment_mlb = MultiLabelBinarizer(classes=sentiment_labels)
emotion_mlb = MultiLabelBinarizer(classes=emotion_labels)

train_df["Sentiment"] = sentiment_mlb.fit_transform(train_df[["Sentiment"]].values).tolist()
train_df["Emotion"] = emotion_mlb.fit_transform(train_df[["Emotion"]].values).tolist()

test_df["Sentiment"] = sentiment_mlb.transform(test_df[["Sentiment"]].values).tolist()
test_df["Emotion"] = emotion_mlb.transform(test_df[["Emotion"]].values).tolist()

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

# Tokenization function
def tokenize_data(examples):
    return tokenizer(examples["Utterance"], padding="max_length", truncation=True, return_tensors="pt")

# Tokenize utterances
train_encodings = tokenize_data({"Utterance": list(train_df["Utterance"])})
test_encodings = tokenize_data({"Utterance": list(test_df["Utterance"])})

# Convert labels to tensor (combine Sentiment & Emotion labels)
train_labels = torch.tensor([s + e for s, e in zip(train_df["Sentiment"], train_df["Emotion"])], dtype=torch.float)
test_labels = torch.tensor([s + e for s, e in zip(test_df["Sentiment"], test_df["Emotion"])], dtype=torch.float)

# Define Custom Dataset Class
class MELDMultiLabelDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

# Create dataset objects
train_dataset = MELDMultiLabelDataset(train_encodings, train_labels)
test_dataset = MELDMultiLabelDataset(test_encodings, test_labels)

# Load Model for Multi-Label Classification
num_labels = len(sentiment_labels) + len(emotion_labels)  # Total sentiment + emotion labels
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=num_labels,
    problem_type="multi_label_classification"
)

# Define Training Arguments
training_args = TrainingArguments(
    output_dir="./results_multilabel",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    save_strategy="epoch",
    logging_dir="./logs",
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Train the model
trainer.train()

# Save trained model & tokenizer
model.save_pretrained("./fine_tuned_meld_multilabel")
tokenizer.save_pretrained("./fine_tuned_meld_multilabel")
