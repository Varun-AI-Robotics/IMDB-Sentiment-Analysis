import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import text_preprocessing

TRANSFORMER_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

EXAMPLE_REVIEWS = {
    "Positive": (
        "This movie was a masterpiece! The acting was brilliant, the story kept "
        "me hooked from start to finish, and the ending was deeply moving."
    ),
    "Negative": (
        "What a complete waste of time. The plot made no sense, the dialogue "
        "was cringe-worthy, and the pacing dragged on forever."
    ),
    "Negation": (
        "The movie was not bad at all, actually quite enjoyable."
    ),
    "Long review": (
        " ".join(
            [
                "I went into this film expecting a predictable drama, and while the "
                "opening act felt a bit slow, the performances steadily won me over."
            ]
            * 18
        )
        + " Overall, it turned out to be a surprisingly compelling and heartfelt movie."
    ),
}

# Page configuration
st.set_page_config(
    page_title="NeuroNLP Sentiment Studio",
    page_icon=":material/analytics:",
    layout="wide",
)


# Load scikit-learn model only once
@st.cache_resource
def load_sklearn_model():
    model_path = Path(__file__).parent / "sentiment_pipeline.joblib"
    return joblib.load(model_path)


# Load Hugging Face transformer only once (when Compare mode is used)
@st.cache_resource(
    show_spinner="Loading DistilBERT transformer (first run downloads ~250 MB)..."
)
def load_transformer_model():
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=TRANSFORMER_MODEL)


def set_review_text(state_key: str, text: str) -> None:
    st.session_state[state_key] = text


def render_example_buttons(state_key: str, key_prefix: str) -> None:
    st.caption("Try an example review:")
    with st.container(horizontal=True):
        for label, text in EXAMPLE_REVIEWS.items():
            st.button(
                label,
                key=f"{key_prefix}_example_{label.lower().replace(' ', '_')}",
                on_click=set_review_text,
                args=(state_key, text),
            )


def predict_sklearn(model, review: str) -> dict:
    start = time.perf_counter()
    prediction = int(model.predict([review])[0])
    probabilities = model.predict_proba([review])[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    classes = list(model.classes_)
    pos_idx = classes.index(1)
    neg_idx = classes.index(0)

    return {
        "sentiment": "Positive" if prediction == 1 else "Negative",
        "confidence": float(max(probabilities) * 100.0),
        "positive_prob": float(probabilities[pos_idx] * 100.0),
        "negative_prob": float(probabilities[neg_idx] * 100.0),
        "elapsed_ms": elapsed_ms,
    }


def predict_transformer(hf_pipe, review: str) -> dict:
    start = time.perf_counter()
    result = hf_pipe(review, truncation=True)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    sentiment = "Positive" if result["label"] == "POSITIVE" else "Negative"
    score_pct = float(result["score"] * 100.0)
    pos_prob = score_pct if sentiment == "Positive" else 100.0 - score_pct
    neg_prob = 100.0 - pos_prob

    return {
        "sentiment": sentiment,
        "confidence": score_pct,
        "positive_prob": pos_prob,
        "negative_prob": neg_prob,
        "elapsed_ms": elapsed_ms,
    }


def render_prediction_card(
    title: str,
    subtitle: str,
    result: dict,
    truncated_note: str | None = None,
) -> None:
    st.markdown(f"**{title}**")
    st.caption(subtitle)

    if result["sentiment"] == "Positive":
        st.success("Positive sentiment", icon=":material/thumb_up:")
    else:
        st.error("Negative sentiment", icon=":material/thumb_down:")

    col_conf, col_time = st.columns(2)
    col_conf.metric("Confidence", f"{result['confidence']:.2f}%")
    col_time.metric("Inference time", f"{result['elapsed_ms']:.2f} ms")

    st.caption(
        f"Positive: {result['positive_prob']:.2f}%  ·  "
        f"Negative: {result['negative_prob']:.2f}%"
    )
    if truncated_note:
        st.caption(truncated_note)


try:
    sk_model = load_sklearn_model()
except Exception as exc:
    st.error(f"Unable to load scikit-learn model: {exc}", icon=":material/error:")
    st.stop()

# App heading
st.title("NeuroNLP: Sentiment studio", icon=":material/psychology:")
st.write(
    "Analyze movie and product reviews with your trained scikit-learn model "
    "and compare it side by side with a pre-trained Hugging Face transformer."
)

# How it works section
with st.expander("How it works", icon=":material/info:"):
    how_col1, how_col2 = st.columns(2, border=True)
    with how_col1:
        st.markdown("**Trained model: TF-IDF + Logistic Regression**")
        st.write(
            "Trained on 40,000 IMDB reviews using `text_preprocessing.clean_text` "
            "(lowercasing, HTML tag removal, punctuation stripping) followed by "
            "unigram + bigram TF-IDF features (`max_features=10000`) and Logistic Regression. "
            "Runs in under a millisecond on CPU, though it can miss subtle negation like "
            "*\"not bad\"*."
        )
    with how_col2:
        st.markdown("**Pre-trained transformer: DistilBERT SST-2**")
        st.write(
            f"Uses `{TRANSFORMER_MODEL}` from Hugging Face. Attention layers capture "
            "context, phrasing, and negation that bag-of-words models miss. "
            "Inputs run with `truncation=True` so reviews longer than 512 tokens never "
            "crash, and the model is cached once with `@st.cache_resource`."
        )

# Create tabs
tab_single, tab_batch, tab_compare = st.tabs([
    ":material/edit_note: Single review",
    ":material/upload_file: Batch CSV",
    ":material/compare_arrows: Compare models",
])

# -----------------------------
# TAB 1: SINGLE REVIEW ANALYSIS
# -----------------------------
with tab_single:
    st.subheader("Analyze a single review")

    if "single_review" not in st.session_state:
        st.session_state["single_review"] = ""

    render_example_buttons("single_review", "single")

    review = st.text_area(
        "Enter your review",
        key="single_review",
        placeholder="Write your movie review here...",
        height=150,
    )

    if st.button(
        "Analyze sentiment",
        key="analyze_single",
        type="primary",
        icon=":material/play_arrow:",
    ):
        if not review.strip():
            st.warning("Please enter a review.", icon=":material/warning:")
        elif len(text_preprocessing.clean_text(review).split()) < 3:
            st.warning(
                "Please enter at least 3 words for analysis.",
                icon=":material/warning:",
            )
        else:
            try:
                res = predict_sklearn(sk_model, review)
                with st.container(border=True):
                    render_prediction_card(
                        "TF-IDF + Logistic Regression",
                        "Trained on IMDB dataset",
                        res,
                    )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}", icon=":material/error:")

# -----------------------------
# TAB 2: BATCH CSV ANALYSIS
# -----------------------------
with tab_batch:
    st.subheader("Analyze multiple reviews from CSV")

    uploaded_file = st.file_uploader(
        "Upload a UTF-8 CSV file",
        type=["csv"],
    )

    if uploaded_file is not None:
        if not uploaded_file.name.lower().endswith(".csv"):
            st.error("Please upload a valid CSV file.", icon=":material/error:")
        elif uploaded_file.size == 0:
            st.error("The uploaded file is empty.", icon=":material/error:")
        else:
            try:
                df = pd.read_csv(uploaded_file)

                if df.empty:
                    st.warning(
                        "The CSV contains no records.",
                        icon=":material/warning:",
                    )
                elif len(df.columns) == 0:
                    st.error("No columns found in the CSV.", icon=":material/error:")
                else:
                    st.success(
                        f"Loaded {len(df)} rows.",
                        icon=":material/check_circle:",
                    )

                    st.caption("Dataset preview (first 10 rows)")
                    st.dataframe(
                        df.head(10),
                        alt="Preview of the first 10 rows of the uploaded dataset",
                    )

                    text_column = st.selectbox(
                        "Select the review text column",
                        df.columns,
                    )

                    if st.button(
                        "Analyze all reviews",
                        key="analyze_batch",
                        type="primary",
                        icon=":material/analytics:",
                    ):
                        results = df.copy()

                        valid_mask = (
                            results[text_column]
                            .fillna("")
                            .astype(str)
                            .apply(text_preprocessing.clean_text)
                            .str.split()
                            .str.len()
                            >= 3
                        )

                        valid_reviews = (
                            results.loc[valid_mask, text_column]
                            .astype(str)
                            .tolist()
                        )

                        results["Predicted Sentiment"] = (
                            "Skipped: Empty or short review"
                        )
                        results["Confidence"] = float("nan")

                        if valid_reviews:
                            predicted = sk_model.predict(valid_reviews)
                            probabilities = sk_model.predict_proba(valid_reviews)

                            sentiments = [
                                "Positive" if pred == 1 else "Negative"
                                for pred in predicted
                            ]
                            confidences = [
                                round(float(max(prob) * 100.0), 2)
                                for prob in probabilities
                            ]

                            results.loc[valid_mask, "Predicted Sentiment"] = sentiments
                            results.loc[valid_mask, "Confidence"] = confidences

                        skipped = int((~valid_mask).sum())
                        if skipped:
                            st.warning(
                                f"{skipped} blank or short reviews were skipped.",
                                icon=":material/warning:",
                            )

                        st.success(
                            "Batch analysis completed.",
                            icon=":material/check_circle:",
                        )

                        sentiment_counts = (
                            results.loc[valid_mask, "Predicted Sentiment"]
                            .value_counts()
                            .reindex(["Positive", "Negative"], fill_value=0)
                        )
                        positive_count = int(sentiment_counts["Positive"])
                        negative_count = int(sentiment_counts["Negative"])

                        mcol1, mcol2, mcol3 = st.columns(3)
                        mcol1.metric("Positive reviews", positive_count, border=True)
                        mcol2.metric("Negative reviews", negative_count, border=True)
                        mcol3.metric("Skipped reviews", skipped, border=True)

                        st.subheader("Prediction results")
                        st.dataframe(
                            results,
                            width="stretch",
                            alt="Batch sentiment analysis results with predicted sentiment and confidence",
                        )

                        st.subheader("Sentiment distribution")
                        fig, ax = plt.subplots(figsize=(7, 4))
                        sentiment_counts.plot(
                            kind="bar",
                            ax=ax,
                            color=["#059669", "#DC2626"],
                        )
                        ax.set_xlabel("Sentiment")
                        ax.set_ylabel("Number of reviews")
                        ax.set_title("Positive vs negative reviews")
                        plt.xticks(rotation=0)
                        plt.tight_layout()
                        st.pyplot(
                            fig,
                            alt="Bar chart comparing counts of positive and negative reviews",
                        )
                        plt.close(fig)

                        csv_data = results.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="Download results",
                            data=csv_data,
                            file_name="sentiment_results.csv",
                            mime="text/csv",
                            icon=":material/download:",
                        )

            except pd.errors.EmptyDataError:
                st.error(
                    "The uploaded CSV has no readable data.",
                    icon=":material/error:",
                )
            except pd.errors.ParserError:
                st.error(
                    "Invalid CSV format. Please check your file.",
                    icon=":material/error:",
                )
            except UnicodeDecodeError:
                st.error(
                    "Unable to read the CSV file encoding. Please save it as UTF-8 and try again.",
                    icon=":material/error:",
                )
            except Exception as exc:
                st.error(
                    f"Something went wrong: {exc}",
                    icon=":material/error:",
                )

# -----------------------------
# TAB 3: COMPARE MODELS
# -----------------------------
with tab_compare:
    st.subheader("Compare trained model vs pre-trained transformer")
    st.caption(
        f"Runs both TF-IDF + Logistic Regression and `{TRANSFORMER_MODEL}` "
        "on the same text. The transformer is cached with `@st.cache_resource` "
        "so it loads only once."
    )

    if "compare_review" not in st.session_state:
        st.session_state["compare_review"] = EXAMPLE_REVIEWS["Negation"]

    render_example_buttons("compare_review", "compare")

    compare_text = st.text_area(
        "Enter a review to compare both models",
        key="compare_review",
        placeholder="Paste a short, tricky, or very long movie review...",
        height=160,
    )

    if st.button(
        "Compare models",
        key="run_compare",
        type="primary",
        icon=":material/compare_arrows:",
    ):
        if not compare_text.strip():
            st.warning("Please enter a review.", icon=":material/warning:")
        elif len(text_preprocessing.clean_text(compare_text).split()) < 3:
            st.warning(
                "Please enter at least 3 words for comparison.",
                icon=":material/warning:",
            )
        else:
            try:
                sk_res = predict_sklearn(sk_model, compare_text)
            except Exception as exc:
                st.error(
                    f"scikit-learn prediction failed: {exc}",
                    icon=":material/error:",
                )
                sk_res = None

            try:
                hf_pipe = load_transformer_model()
                hf_res = predict_transformer(hf_pipe, compare_text)
            except Exception as exc:
                st.error(
                    f"Transformer model unavailable: {exc}. "
                    "Make sure `transformers` and `torch` are installed and you have "
                    "internet access for the first download.",
                    icon=":material/error:",
                )
                hf_res = None

            if sk_res and hf_res:
                approx_words = len(compare_text.split())
                trunc_note = (
                    f"Input ({approx_words} words) safely truncated to 512 tokens (`truncation=True`)."
                    if approx_words > 380
                    else "Ran with `truncation=True` (safe up to arbitrary length)."
                )

                col_sk, col_hf = st.columns(2, border=True)
                with col_sk:
                    render_prediction_card(
                        "TF-IDF + Logistic Regression",
                        "Your trained scikit-learn pipeline",
                        sk_res,
                    )
                with col_hf:
                    render_prediction_card(
                        "DistilBERT (Hugging Face)",
                        TRANSFORMER_MODEL,
                        hf_res,
                        truncated_note=trunc_note,
                    )

                if sk_res["sentiment"] == hf_res["sentiment"]:
                    st.success(
                        f"Both models agree: **{sk_res['sentiment']}**.",
                        icon=":material/check_circle:",
                    )
                else:
                    st.warning(
                        f"Models disagree — TF-IDF predicted **{sk_res['sentiment']}**, "
                        f"while DistilBERT predicted **{hf_res['sentiment']}**.",
                        icon=":material/difference:",
                    )

                if sk_res["elapsed_ms"] > 0:
                    ratio = hf_res["elapsed_ms"] / sk_res["elapsed_ms"]
                    if ratio >= 1:
                        st.caption(
                            f"Speed note: TF-IDF + Logistic Regression was about "
                            f"{ratio:.1f}x faster on this review "
                            f"({sk_res['elapsed_ms']:.2f} ms vs {hf_res['elapsed_ms']:.2f} ms)."
                        )
                    else:
                        st.caption(
                            f"Speed note: DistilBERT was faster on this single call "
                            f"({hf_res['elapsed_ms']:.2f} ms vs {sk_res['elapsed_ms']:.2f} ms)."
                        )
