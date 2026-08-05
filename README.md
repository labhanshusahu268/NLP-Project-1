# 🎭 Emotion Sense NLP

A Natural Language Processing project that detects human **emotions** (anger, fear, joy, love, sadness, surprise) from raw text using classic machine learning techniques. The pipeline covers text cleaning, feature extraction (Bag-of-Words & TF-IDF), and classification using Naive Bayes and Logistic Regression.

## 📌 Overview

Given a piece of text, the model predicts which of the following six emotions it expresses:

- 😠 Anger
- 😨 Fear
- 😄 Joy
- ❤️ Love
- 😢 Sadness
- 😲 Surprise

The project is implemented end-to-end in a single Jupyter Notebook (`project1.ipynb`), making it easy to follow every step from raw data to a trained model.

## 🗂️ Dataset

The project uses `train.txt`, a labeled dataset of **16,000 text samples**, where each line contains a sentence and its corresponding emotion label separated by a semicolon:

```
i didnt feel humiliated;sadness
i am feeling grouchy;anger
i feel romantic too;love
```

**Class distribution:**

| Emotion  | Samples |
|----------|---------|
| Joy      | 5,362   |
| Sadness  | 4,666   |
| Anger    | 2,159   |
| Fear     | 1,937   |
| Love     | 1,304   |
| Surprise | 572     |

## ⚙️ Project Workflow

1. **Data Loading** — Read `train.txt` into a Pandas DataFrame (`text`, `emotion`).
2. **Label Encoding** — Map emotion strings to numeric labels.
3. **Text Preprocessing**
   - Lowercasing
   - Punctuation removal
   - Digit removal
   - Non-ASCII / emoji removal
   - Stopword removal (using NLTK)
4. **Train/Test Split** — 80/20 split using `train_test_split`.
5. **Feature Extraction**
   - Bag-of-Words (`CountVectorizer`)
   - TF-IDF (`TfidfVectorizer`)
6. **Model Training & Evaluation**
   - Multinomial Naive Bayes (BoW)
   - Multinomial Naive Bayes (TF-IDF)
   - Logistic Regression (TF-IDF)

## 📊 Results

| Model                              | Features | Accuracy |
|-------------------------------------|----------|----------|
| Multinomial Naive Bayes             | BoW      | 76.8%    |
| Multinomial Naive Bayes             | TF-IDF   | 66.1%    |
| **Logistic Regression**             | **TF-IDF** | **86.3%** |

✅ **Logistic Regression with TF-IDF features** gave the best performance among the tested models.

## 🛠️ Tech Stack

- **Python 3**
- **Pandas / NumPy** — data handling
- **Matplotlib / Seaborn** — visualization
- **NLTK** — text preprocessing (stopwords, tokenization)
- **Scikit-learn** — feature extraction & ML models

## 🚀 Getting Started

### Prerequisites

```bash
pip install numpy pandas matplotlib seaborn nltk scikit-learn jupyter
```

### Run the project

```bash
git clone https://github.com/labhanshusahu268/Emotion-Sense-NLP.git
cd Emotion-Sense-NLP
jupyter notebook project1.ipynb
```

The notebook will automatically download the required NLTK resources (`punkt`, `stopwords`) on first run.

## 📁 Repository Structure

```
Emotion-Sense-NLP/
├── project1.ipynb   # Main notebook: preprocessing, training, evaluation
├── train.txt         # Labeled emotion dataset (16,000 samples)
└── README.md
```

## 🔮 Future Improvements

- Add a separate held-out test set for more robust evaluation
- Experiment with word embeddings (Word2Vec, GloVe) and deep learning models (LSTM, BERT)
- Handle class imbalance (e.g., SMOTE, class weighting)
- Build a simple web app / API to try the model interactively

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/labhanshusahu268/Emotion-Sense-NLP/issues).

## 📄 License

This project is open source and available for learning and experimentation purposes.

## 👤 Author

**Labhanshu Sahu**
GitHub: [@labhanshusahu268](https://github.com/labhanshusahu268)

---

⭐ If you found this project helpful, consider giving it a star on GitHub!
