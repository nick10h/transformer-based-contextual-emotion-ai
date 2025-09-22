# Context-Aware Emotion Detection in Multi-Turn Dialogues

## Overview

This project aims to develop an accurate, context-aware emotion detection model that can effectively analyze multi-turn dialogues using advanced NLP techniques. The goal is to enhance contextual understanding, robustness, and real-world applicability in conversational AI systems.

## Objectives

- *Context-Sensitive NLP Model:* Capture long-range dependencies in multi-turn dialogues to improve emotion recognition.
- *Multimodal Data Integration:* Incorporate text, audio, and visual data to enhance emotional context understanding.
- *Commonsense Knowledge Integration:* Utilize external knowledge sources like ConceptNet or SenticNet to infer implicit emotions and sentiment transitions.
- *Speaker-Specific Emotion Modeling:* Analyze individual conversational styles and track sentiment shifts over multiple turns.
- *Ambiguity and Sarcasm Detection:* Leverage advanced NLP techniques such as self-supervised learning and contrastive learning to address challenges in ambiguity and sarcasm detection.
- *Computational Efficiency:* Optimize the model for real-time processing and scalability in practical conversational AI applications.
- *Fairness and Bias Mitigation:* Evaluate datasets for potential biases and implement strategies to improve ethical AI decision-making.
- *Benchmarking:* Compare model performance against existing state-of-the-art approaches using standardized datasets and evaluation metrics like accuracy, F1-score, and weighted precision.

## Research Gaps Addressed

- *Subtlety and Nuance:* Detect subtle emotional cues and nuances in conversations, including sarcasm and irony.
- *Data Sparsity:* Address the lack of labeled data for specific domains such as mental health counseling or customer service interactions.
- *Code-Switching and Multilingualism:* Handle conversations involving multiple languages within the same dialogue.
- *Multimodal Information Integration:* Effectively integrate and fuse information from different modalities to improve emotion detection accuracy.
- *Ethical Considerations:* Develop ethical guidelines and frameworks for the development and deployment of emotion detection technologies.

## Literature Review

### 1. [EmotionLines: An Emotion Corpus of Multi-Party Conversations (Hsu et al., 2018)](https://arxiv.org/abs/1802.08379)
- Large-scale dataset for multi-party emotion recognition.
- Explored different context window sizes.
- Context-aware analysis improved performance compared to isolated utterances.

### 2. [Multilogue-Net: A Context-Aware RNN for Multi-modal Emotion Detection and Sentiment Analysis in Conversation (Shenoy & Sardana, 2023)](https://aclanthology.org/2020.challengehml-1.3/)
- Context-aware RNN architecture for multi-turn dialogues.
- Attention mechanisms to focus on relevant conversation history.
- Achieved state-of-the-art results on benchmark datasets.

### 3. [MTP: A Dataset for Multi-Modal Turning Points in Casual Conversations (Ho et al., 2024)](https://aclanthology.org/2024.acl-short.30/)
- Dataset identifies conversational turning points where emotional shifts occur.
- Provides annotations for both type of turning point and associated emotions.
- Facilitates research on emotion dynamics and prediction.

### 4. [SemEval-2019 Task 3: EmoContext Contextual Emotion Detection in Text](https://aclanthology.org/S19-2005/)
- Shared task at SemEval-2019 focused on context-aware emotion recognition.
- Standardized benchmark dataset and evaluation metrics.
- Promoted collaboration and advancement in the field.

### 5. [Emotional Conversation Generation with Heterogeneous Graph Neural Network (Liang et al., 2022)](https://www.sciencedirect.com/science/article/abs/pii/S0004370222000546)
- Heterogeneous GNN to capture speaker-utterance-emotion relationships.
- Generates emotionally coherent and contextually appropriate responses.
- Incorporating graph structures improves understanding of conversational dynamics.

### 6. [NaRLE: Natural Language Models using Reinforcement Learning with Emotion Feedback (Zhou et al., 2021)](https://arxiv.org/abs/2110.02148)
- Reinforcement learning approach for context-aware emotion recognition.
- Emotion feedback used as a reward signal.
- Achieves more robust emotion detection in multi-turn conversations.

### 7. [EmotionX-KU: BERT-Max based Contextual Emotion Classifier (Yang et al., 2019)](https://arxiv.org/abs/1906.11565)
- BERT-based context-aware emotion classification.
- Max-pooling to capture salient emotional features from conversation history.
- Competitive performance on benchmark datasets.

## Features

- Multi-turn dialogue emotion detection
- Context-aware transformer-based NLP models
- Integration of multimodal inputs (text, audio, visual)
- Speaker-specific emotion tracking
- Bias evaluation and fairness strategies
- Real-time and scalable processing

## Getting Started

### Prerequisites
- Python 3.7+
- pip (Python package installer)

### Installation
```

git clone https://github.com/nick10h/transformer-based-contextual-emotion-ai.git
```
```
cd Transformer-Based-Contextual-Emotion-AI
```
```
pip install -r requirements.txt
```
```
python main.py
```


## Evaluation

The model is evaluated on standardized datasets using metrics like:

- *Accuracy* – Measures the overall correctness of predictions.
- *F1-score* – Harmonic mean of precision and recall, useful for imbalanced classes.
- *Precision* – Fraction of correctly predicted positive observations among all predicted positives.
- *Recall* – Fraction of correctly predicted positive observations among all actual positives.
- *Weighted Precision* – Accounts for class imbalance by weighting precision by class support.
- *Weighted Recall* – Accounts for class imbalance by weighting recall by class support.
- *Macro F1-score* – Average F1-score across all classes treating each class equally.
- *Confusion Matrix* – Shows detailed performance across classes to identify misclassifications.


## Significance

This project advances context-aware emotion detection, enabling empathetic and responsive AI systems for applications in:

- Mental health support
- Customer service
- Education
- Conversational AI assistants

## References

- Hsu et al., EmotionLines: An Emotion Corpus of Multi-Party Conversations, 2018  
- Shenoy & Sardana, Multilogue-Net: Context-Aware RNN for Multi-modal Emotion Detection, 2023  
- Ho et al., MTP: Multi-Modal Turning Points in Casual Conversations, 2024  
- SemEval 2019 EmoContext Shared Task  
- Liang et al., Emotional Conversation Generation with Heterogeneous Graph Neural Network, 2022  
- Zhou et al., NaRLE: NLP Models using Reinforcement Learning with Emotion Feedback, 2021  
- Yang et al., EmotionX-KU: BERT-Max Based Contextual Emotion Classifier, 2019
