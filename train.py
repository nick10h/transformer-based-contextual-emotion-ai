import pandas as pd

# Load MELD dataset (Change path accordingly)
train_df = pd.read_csv("MELD/train_sent_emo.csv")
test_df = pd.read_csv("MELD/dev_sent_emo.csv")

from sklearn.preprocessing import LabelEncoder

# Encode sentiment labels (0: negative, 1: neutral, 2: positive)
label_encoder = LabelEncoder()
train_df["Sentiment"] = label_encoder.fit_transform(train_df["Sentiment"])
test_df["Sentiment"] = label_encoder.transform(test_df["Sentiment"])

from transformers import AutoTokenizer

# Load DistilBERT tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

# Define tokenization function
def tokenize_data(examples):
    return tokenizer(examples["Utterance"], padding="max_length", truncation=True)

# Apply tokenization
train_encodings = tokenizer(list(train_df["Utterance"]), padding=True, truncation=True, return_tensors="pt")
test_encodings = tokenizer(list(test_df["Utterance"]), padding=True, truncation=True, return_tensors="pt")

# Convert labels to tensor
import torch
train_labels = torch.tensor(train_df["Sentiment"].values)
test_labels = torch.tensor(test_df["Sentiment"].values)

from torch.utils.data import Dataset

class MELDDataset(Dataset):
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
train_dataset = MELDDataset(train_encodings, train_labels)
test_dataset = MELDDataset(test_encodings, test_labels)

from transformers import AutoModelForSequenceClassification

# Load DistilBERT model with classification head (3 classes)
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=3)

from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",  # Save model
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    save_strategy="epoch",
    logging_dir="./logs",
)

from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Train the model
trainer.train()

model.save_pretrained("./fine_tuned_meld_model")
tokenizer.save_pretrained("./fine_tuned_meld_model")
