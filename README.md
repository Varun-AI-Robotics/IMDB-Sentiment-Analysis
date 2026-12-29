# NeuroNLP: Sentiment Studio (IMDB Sentiment Analysis)

A sentiment analysis studio built with **Streamlit**, **scikit-learn**, and **Hugging Face Transformers**. It lets you analyze single movie/product reviews, score batch CSV files, and compare a custom-trained **TF-IDF + Logistic Regression** pipeline side by side against a pre-trained **DistilBERT** transformer on accuracy, confidence, and latency.

## Features

- **Single review analysis** — Classify any review with prediction confidence, class probabilities, inference time, and clickable example reviews (positive, negative, negation, and long review).
- **Batch CSV analysis** — Upload a UTF-8 `.csv` file, preview the first 10 rows, select the text column, automatically skip blank/short/HTML-only rows, view summary KPIs and a sentiment distribution bar chart, and download `sentiment_results.csv`.
- **Compare models (Capstone)** — Run both **TF-IDF + Logistic Regression** and **`distilbert-base-uncased-finetuned-sst-2-english`** side by side on the same input with agreement/disagreement indicators, per-call latency in milliseconds, and `truncation=True` so reviews over 512 tokens never crash.
- **Cached loading** — Both models are cached with `@st.cache_resource` so they load once per session rather than on every button click. The transformer loads lazily when you use **Compare models**, keeping app startup fast.
- **How it works & consistent theming** — Built-in expandable guide explaining both models and a clean dual-mode light/dark theme in `.streamlit/config.toml`.

## Model Comparison (300 IMDB Test Reviews)

Both models were evaluated on the exact same 300-review sample (`random_state=42`, 151 positive / 149 negative) from the Week 1 held-out IMDB test split on CPU:

![Accuracy and CPU latency comparison between TF-IDF + Logistic Regression and DistilBERT SST-2](assets/model_comparison.png)

| Model | Accuracy | F1 Score | Total Time (300 reviews) | Avg Time / Review |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** *(trained on IMDB)* | **92.00%** | **0.9236** | 0.36 s | **1.19 ms** |
| **DistilBERT SST-2** *(pre-trained HF, `truncation=True`)* | 91.33% | 0.9103 | 32.58 s | 108.58 ms |

- **Model agreement:** `86.67%` on the 300-review sample
- **Speedup:** TF-IDF + Logistic Regression was **~90.9× faster** on CPU

### Accuracy vs. Speed Trade-off

On the 300-review IMDB test sample (CPU), our trained **TF-IDF + Logistic Regression** model achieved **92.00% accuracy** (F1 = 0.9236) in just **1.19 ms/review**, while the pre-trained **DistilBERT SST-2** transformer achieved **91.33% accuracy** (F1 = 0.9103) in **108.58 ms/review** — making TF-IDF roughly **90.9× faster**. The domain-trained TF-IDF model slightly edged out DistilBERT on full IMDB reviews because it was trained specifically on long IMDB movie reviews without the 512-token truncation limit, whereas DistilBERT excels at compositional context and negation on shorter text (correctly predicting *"The movie was not bad at all."* as **POSITIVE** at 99.80% confidence where TF-IDF predicted **Negative**). In practice, TF-IDF + Logistic Regression is the better choice for high-volume batch scoring or low-latency CPU deployments, while a pre-trained transformer (ideally fine-tuned on IMDB or served on GPU) shines when nuanced phrasing and negation matter more than raw speed.

### 5-Sentence Transformer Pipeline Check

Sample output from `pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")`:

| Sentence | Label | Score |
| :--- | :---: | :---: |
| This movie was absolutely fantastic! | POSITIVE | 0.9999 |
| The movie was boring and disappointing. | NEGATIVE | 0.9998 |
| The acting was excellent and the story was amazing. | POSITIVE | 0.9999 |
| I did not enjoy this movie. | NEGATIVE | 0.9986 |
| The movie was not bad at all. | POSITIVE | 0.9980 |

## Full Test Set Evaluation (Week 1–2 Baseline)

Trained on the **IMDB Dataset of 50,000 Movie Reviews** (25,000 positive, 25,000 negative) using a stratified 80/20 split (40,000 train / 10,000 test) in `Task 2 SkillMe.ipynb`.

| Model | Accuracy | F1 Score |
| :--- | :---: | :---: |
| **Logistic Regression (TF-IDF, Unigram + Bigram)** *(saved)* | **0.9032** | **0.9039** |
| Logistic Regression (TF-IDF, Unigram) | 0.8992 | 0.8999 |
| Logistic Regression (CountVectorizer baseline) | 0.8810 | 0.8800 |
| Multinomial Naive Bayes (TF-IDF, Unigram) | 0.8595 | 0.8596 |

## Project Structure

```text
IMDB-Sentiment-Analysis/
├── app.py                      # Streamlit web app (Single, Batch CSV, Compare models)
├── text_preprocessing.py       # Shared text cleaning function used by training & inference
├── sentiment_pipeline.joblib   # Trained scikit-learn TF-IDF + Logistic Regression pipeline
├── Task 2 SkillMe.ipynb        # Weeks 1–4 notebook (training, evaluation, transformer benchmark)
├── requirements.txt            # Python dependencies
├── assets/
│   └── model_comparison.png    # Accuracy vs. latency benchmark chart
├── .streamlit/
│   └── config.toml             # Dual-mode light/dark Streamlit theme
└── README.md                   # Project documentation
```

> **Important:** `text_preprocessing.py` must remain importable when loading `sentiment_pipeline.joblib`, because the pipeline's `TfidfVectorizer` references `text_preprocessing.clean_text` as its preprocessor.

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Varun-AI-Robotics/IMDB-Sentiment-Analysis.git
cd IMDB-Sentiment-Analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. The first time you run **Compare models**, Hugging Face downloads `distilbert-base-uncased-finetuned-sst-2-english` (~250 MB) and caches it locally.

## Screenshots & Demo

- Benchmark chart: [`assets/model_comparison.png`](assets/model_comparison.png) *(shown above)*
- App screenshots: Add captures of the **Single review**, **Batch CSV**, and **Compare models** tabs inside `assets/` after running locally.
- 60-second demo checklist:
  1. Analyze a single review (e.g., click the **Positive** or **Negative** example button).
  2. Upload a CSV in **Batch CSV**, run analysis, and show the distribution chart + download button.
  3. Open **Compare models**, click **Negation** (shows DistilBERT handling *"not bad"*) and **Long review** (shows `truncation=True` running safely without crashing).

## Retraining the Model

1. Place `IMDB Dataset.csv` locally and update the dataset path in `Task 2 SkillMe.ipynb` (currently `r"D:\SkillMe\Week 1\IMDB Dataset.csv"`).
2. Run all cells to train, compare, benchmark against DistilBERT, and export `sentiment_pipeline.joblib`.
3. Keep `clean_text` imported from `text_preprocessing.py` — **do not** redefine `def clean_text` inside the notebook, or `joblib.dump` will bind the pipeline to `__main__.clean_text` and fail to load in Streamlit.

## Known Limitations

- **Bag-of-words negation:** The TF-IDF model can misclassify subtle negation (e.g., *"not bad at all"*).
- **Transformer truncation:** DistilBERT truncates inputs beyond 512 tokens (`truncation=True`), which can drop sentiment cues at the end of very long reviews.
- **CSV encoding:** Uploaded CSV files must be UTF-8 encoded.
- **CPU latency:** On CPU, DistilBERT is ~90.9× slower per review than TF-IDF + Logistic Regression; batch mode uses the fast scikit-learn pipeline by default.

## Next Steps

- **Stretch goal:** Add a **"Find similar reviews"** search tab using `sentence-transformers` embeddings and cosine similarity.
- **Domain fine-tuning:** Fine-tune DistilBERT directly on the IMDB dataset for higher accuracy on long reviews.
- **Speed optimization:** Export the transformer to ONNX / quantized INT8 to cut CPU inference latency.
- **Explainability:** Highlight top contributing words/phrases next to each prediction (e.g., Logistic Regression coefficients or SHAP).
- **Reproducibility:** Pin exact package versions in `requirements.txt` and deploy the app to Streamlit Community Cloud.
