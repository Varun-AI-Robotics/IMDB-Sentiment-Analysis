# IMDB Sentiment Analysis

A machine learning web application built with **Streamlit** and **scikit-learn** that classifies movie and product reviews as **Positive** or **Negative** with prediction confidence scores. Supports both single-review analysis and batch CSV processing.

## Features

- **Single Review Analysis**
  - Paste any review and get the predicted sentiment (`Positive` / `Negative`), overall confidence, and class probabilities.
  - Validates that the review contains at least 3 words *after* cleaning (HTML tags and punctuation are stripped first).
- **Batch CSV Analysis**
  - Upload a `.csv` file, preview the first 10 rows, and choose the column containing review text.
  - Automatically skips blank, short (< 3 cleaned words), or non-string rows with a warning.
  - Displays summary counts (`Positive Reviews`, `Negative Reviews`), a sentiment distribution bar chart, and a results table with `Predicted Sentiment` and `Confidence` columns.
  - Download the annotated results as `sentiment_results.csv`.
  - Handles empty files, malformed CSVs, and non-UTF-8 encodings with clear error messages.

## Project Structure

```text
IMDB-Sentiment-Analysis/
├── app.py                      # Streamlit web application
├── text_preprocessing.py       # Shared text cleaning function used by training & inference
├── sentiment_pipeline.joblib   # Trained scikit-learn TF-IDF + Logistic Regression pipeline
├── Task 2 SkillMe.ipynb        # Model training, comparison, evaluation, and export notebook
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

> **Important:** `text_preprocessing.py` must remain importable when loading `sentiment_pipeline.joblib`, because the pipeline's `TfidfVectorizer` references `text_preprocessing.clean_text` as its preprocessor.

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit app

```bash
streamlit run app.py
```

The app will open in your browser (by default at `http://localhost:8501`).

## Text Preprocessing

All reviews pass through `clean_text()` in `text_preprocessing.py`:

1. Returns `""` for non-string inputs (`None`, `NaN`, etc.).
2. Converts text to lowercase.
3. Replaces `<br>` / `<br />` tags and other HTML tags with spaces.
4. Removes punctuation.
5. Collapses repeated whitespace and trims leading/trailing spaces.

## Model & Evaluation

Trained on the **IMDB Dataset of 50,000 Movie Reviews** (25,000 positive, 25,000 negative) using a stratified 80/20 split (40,000 train / 10,000 test) in `Task 2 SkillMe.ipynb`.

### Model Comparison (TF-IDF, `max_features=10000`)

| Model | Accuracy | F1 Score |
| :--- | :---: | :---: |
| **Logistic Regression (Unigram + Bigram)** *(saved)* | **0.9032** | **0.9039** |
| Logistic Regression (Unigram) | 0.8992 | 0.8999 |
| Multinomial Naive Bayes (Unigram) | 0.8595 | 0.8596 |

*(Baseline CountVectorizer + Logistic Regression achieved **0.8810** accuracy.)*

### Best Model Classification Report (Test Set, 10,000 samples)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Negative | 0.91 | 0.90 | 0.90 | 5,000 |
| Positive | 0.90 | 0.91 | 0.90 | 5,000 |
| **Accuracy** | | | **0.90** | **10,000** |

The saved pipeline (`sentiment_pipeline.joblib`) uses:
- `TfidfVectorizer(preprocessor=clean_text, max_features=10000, ngram_range=(1, 2))`
- `LogisticRegression(max_iter=1000)`

## Retraining the Model

1. Place `IMDB Dataset.csv` locally and update the dataset path in `Task 2 SkillMe.ipynb` (currently set to `r"D:\SkillMe\Week 1\IMDB Dataset.csv"`).
2. Run the notebook cells to train, compare, and export `sentiment_pipeline.joblib`.
3. Keep `clean_text` imported from `text_preprocessing.py` — **do not** redefine `def clean_text` inside the notebook, otherwise `joblib.dump` will bind the pipeline to `__main__.clean_text` and fail to load inside Streamlit.

## Known Limitations

- **Negation & nuance:** Because the model relies on TF-IDF unigrams and bigrams (`max_features=10000`) with a linear classifier, subtle negation or mixed phrasing (e.g., *"The movie was not bad at all, actually quite enjoyable."*) can still be misclassified.
- **Input length:** Reviews with fewer than 3 cleaned words are skipped/rejected to avoid unreliable predictions from empty or near-empty feature vectors.
- **CSV encoding:** Uploaded CSV files must be UTF-8 encoded.
- **Environment compatibility:** `requirements.txt` does not currently pin library versions; loading `sentiment_pipeline.joblib` with a significantly different `scikit-learn` version may emit warnings or require retraining.
