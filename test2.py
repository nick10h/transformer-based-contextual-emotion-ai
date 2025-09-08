import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer
from torch.utils.data import Dataset
from transformers import Trainer

# Load trained model and tokenizer
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained("./fine_tuned_meld_model")
tokenizer = AutoTokenizer.from_pretrained("./fine_tuned_meld_model")

# Load test dataset
test_df = pd.read_csv("MELD/test_sent_emo.csv")

# Encode Sentiment labels
label_encoder = LabelEncoder()
test_df["Sentiment"] = label_encoder.fit_transform(test_df["Sentiment"])

# Tokenize test data
test_encodings = tokenizer(list(test_df["Utterance"]), padding=True, truncation=True, return_tensors="pt")

# Convert labels to tensor
test_labels = torch.tensor(test_df["Sentiment"].values)

# Define MELD Dataset class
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

# Create test dataset object
test_dataset = MELDDataset(test_encodings, test_labels)

# Load training arguments and trainer
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    per_device_eval_batch_size=8,
)

trainer = Trainer(
    model=model,
    args=training_args,
)

# Evaluate model on test dataset
results = trainer.evaluate(test_dataset)
print(results)
