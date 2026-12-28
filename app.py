
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
import text_preprocessing

# Page configuration
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)

# Load model only once
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "sentiment_pipeline.joblib"
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Application heading
st.title("🎬 Sentiment Analyzer")
st.write(
    "Analyze movie and product reviews using "
    "Machine Learning and Natural Language Processing."
)

st.divider()

# Create tabs
tab1, tab2 = st.tabs([
    "Single Review Analysis",
    "Batch CSV Analysis"
])

# -----------------------------
# TAB 1: SINGLE REVIEW
# -----------------------------

with tab1:

    st.subheader("Analyze a Single Review")

    review = st.text_area(
        "Enter your review:",
        placeholder="Write your movie review here...",
        height=150
    )

    if st.button("Analyze Sentiment", key="single"):

        if not review.strip():
            st.warning("Please enter a review.")

        elif len(text_preprocessing.clean_text(review).split()) < 3:
            st.warning(
                "Please enter at least 3 words for analysis."
            )

        else:
            try:
                prediction = model.predict([review])[0]

                probabilities = model.predict_proba([review])[0]

                classes = list(model.classes_)
                positive_index = classes.index(1)

                confidence = max(probabilities) * 100

                if prediction == 1:

                    st.success("Positive Sentiment")

                else:

                    st.error("Negative Sentiment")

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.write(
                    f"Positive probability: "
                    f"{probabilities[positive_index] * 100:.2f}%"
                )

                negative_index = classes.index(0)

                st.write(
                    f"Negative probability: "
                    f"{probabilities[negative_index] * 100:.2f}%"
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# -----------------------------
# TAB 2: BATCH CSV ANALYSIS
# -----------------------------

with tab2:

    st.subheader("Analyze Multiple Reviews")

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        if not uploaded_file.name.lower().endswith(".csv"):

            st.error("Please upload a valid CSV file.")

        elif uploaded_file.size == 0:

            st.error("The uploaded file is empty.")

        else:

            try:

                df = pd.read_csv(uploaded_file)

                if df.empty:

                    st.warning("The CSV contains no records.")

                elif len(df.columns) == 0:

                    st.error("No columns found in the CSV.")

                else:

                    st.success(
                        f"Successfully loaded {len(df)} rows."
                    )

                    st.write("Dataset Preview")

                    st.dataframe(
                        df.head(10),
                        alt="Preview of the first 10 rows of the uploaded dataset"
                    )

                    text_column = st.selectbox(
                        "Select the review text column:",
                        df.columns
                    )

                    if st.button(
                        "Analyze All Reviews",
                        key="batch"
                    ):

                        results = df.copy()

                        predictions = []
                        confidences = []

                        valid_mask = (
                            results[text_column]
                            .fillna("")
                            .astype(str)
                            .apply(text_preprocessing.clean_text)
                            .str.split()
                            .str.len() >= 3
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

                            predicted = model.predict(
                                valid_reviews
                            )

                            probabilities = model.predict_proba(
                                valid_reviews
                            )

                            for pred, prob in zip(
                                predicted, probabilities
                            ):

                                sentiment = (
                                    "Positive"
                                    if pred == 1
                                    else "Negative"
                                )

                                confidence = max(prob) * 100

                                predictions.append(sentiment)
                                confidences.append(
                                    round(confidence, 2)
                                )

                            results.loc[
                                valid_mask,
                                "Predicted Sentiment"
                            ] = predictions

                            results.loc[
                                valid_mask,
                                "Confidence"
                            ] = confidences

                        skipped = int((~valid_mask).sum())

                        if skipped:
                            st.warning(
                                f"{skipped} blank or short reviews "
                                "were skipped."
                            )

                        st.success("Batch analysis completed!")

                        # Display results
                        st.subheader("Prediction Results")

                        st.dataframe(
                            results,
                            width="stretch",
                            alt="Batch sentiment analysis results with predicted sentiment and confidence"
                        )

                        # Sentiment counts
                        sentiment_counts = (
                            results.loc[
                                valid_mask,
                                "Predicted Sentiment"
                            ]
                            .value_counts()
                            .reindex(
                                ["Positive", "Negative"],
                                fill_value=0
                            )
                        )

                        positive_count = int(
                            sentiment_counts["Positive"]
                        )

                        negative_count = int(
                            sentiment_counts["Negative"]
                        )

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Positive Reviews",
                            positive_count
                        )

                        col2.metric(
                            "Negative Reviews",
                            negative_count
                        )

                        # Chart
                        st.subheader("Sentiment Distribution")

                        fig, ax = plt.subplots(figsize=(7, 4))

                        sentiment_counts.plot(
                            kind="bar",
                            ax=ax
                        )

                        ax.set_xlabel("Sentiment")
                        ax.set_ylabel("Number of Reviews")
                        ax.set_title("Positive vs Negative Reviews")

                        plt.xticks(rotation=0)
                        plt.tight_layout()

                        st.pyplot(
                            fig,
                            alt="Bar chart comparing counts of positive and negative reviews"
                        )
                        plt.close(fig)

                        # Download results
                        csv_data = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="Download Results",
                            data=csv_data,
                            file_name="sentiment_results.csv",
                            mime="text/csv"
                        )

            except pd.errors.EmptyDataError:

                st.error(
                    "The uploaded CSV has no readable data."
                )

            except pd.errors.ParserError:

                st.error(
                    "Invalid CSV format. Please check your file."
                )

            except UnicodeDecodeError:

                st.error(
                    "Unable to read the CSV file encoding. Please save it as UTF-8 and try again."
                )

            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )
