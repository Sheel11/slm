# 🧠 Small language model

An educational implementation of a **decoder-only Transformer Language Model** built from scratch using **PyTorch**. This project was developed as part of an academic course to gain an in-depth understanding of the Transformer architecture, language modeling, and sequence generation.

---

## 📖 Overview

The primary objective of this project was to understand the internal working of Transformer-based language models by implementing the architecture from scratch rather than relying on high-level libraries.

The model was trained on an **Odia language corpus** using the **teacher forcing** training strategy and SentencePiece tokenization.

---

## 🚀 Features

- Decoder-only Transformer architecture
- Built entirely using PyTorch
- SentencePiece tokenizer for subword tokenization
- Teacher forcing training approach
- Custom Odia language dataset preparation
- Language modeling using next-token prediction
- Perplexity evaluation

---

## 🏗️ Model Architecture

The model follows a **decoder-only Transformer** architecture consisting of:

- Token Embedding
- Positional Encoding
- Multi-Head Self Attention
- Feed Forward Network
- Layer Normalization
- Residual Connections
- Linear Output Layer

---

## 📂 Dataset

The training dataset was created from an **Odia language corpus**.

### Dataset Statistics

- Language: **Odia**
- Vocabulary Size: **~24,000 unique tokens**
- Tokenizer: **SentencePiece**
- Task: **Next Token Prediction**

---

## 🏋️ Training

The model was trained using the **Teacher Forcing** approach, where the ground truth token from the previous time step is provided as input during training to improve convergence and learning.

### Training Configuration

- Framework: PyTorch
- Tokenizer: SentencePiece
- Training Strategy: Teacher Forcing
- Architecture: Decoder-only Transformer

---

## 📊 Results

| Metric | Value |
|---------|------:|
| Perplexity | **50.96** |

---

## 🛠️ Tech Stack

- Python
- PyTorch
- SentencePiece

---

## 🎯 Learning Outcomes

Through this project, I gained practical experience with:

- Transformer Architecture
- Decoder-only Language Models
- Self-Attention Mechanism
- Positional Encoding
- Teacher Forcing
- Sequence Modeling
- Tokenization using SentencePiece
- Language Model Training
- PyTorch Model Development

---

## 📌 Future Improvements

- Train on a larger Odia corpus
- Experiment with different model sizes
- Implement learning rate scheduling
- Add inference and text generation pipeline
- Compare performance with encoder-decoder architectures

---

## 📚 Academic Purpose

This project was developed as part of an academic course to understand the mathematical and implementation details of Transformer-based language models. The focus was on learning the architecture and training process rather than building a production-ready model.

---
