import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
# Define tokenization function
def tokenize_data(text):
    return tokenizer(text, padding="max_length", truncation=True, return_tensors="pt")

# Sample input sentence
sample_text = "I love this movie, it was amazing!"
tokenized_output = tokenizer(sample_text, padding=True, truncation=True, return_tensors="pt")

# Visualization of tokenized output
print("Tokens:", tokenizer.convert_ids_to_tokens(tokenized_output['input_ids'][0]))
print("Token IDs:", tokenized_output['input_ids'][0].tolist())
print("Attention Mask:", tokenized_output['attention_mask'][0].tolist())

# Plot attention mask
sns.heatmap([tokenized_output['attention_mask'][0].tolist()], annot=True, cmap="Blues", xticklabels=tokenizer.convert_ids_to_tokens(tokenized_output['input_ids'][0]))
plt.xlabel("Tokens")
plt.ylabel("Attention Mask")
plt.title("Visualization of Attention Mask")
plt.show()