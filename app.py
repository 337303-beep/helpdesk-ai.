
from pathlib import Path
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="HelpDesk AI", page_icon="💻")

st.title("HelpDesk AI")
st.write("This app sorts support requests into Technology, Billing, or Account Access.")

st.info(
    "Classroom prototype trained on fictional examples. Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

DATA_FILE = Path(__file__).parent / "tickets.csv"


@st.cache_data
def train_model(csv_contents):
    from io import StringIO

    data = pd.read_csv(StringIO(csv_contents))

    if list(data.columns) != ["request", "category"]:
        raise ValueError("The CSV must contain request and category columns.")

    if data.isnull().any().any():
        raise ValueError("Some data is missing.")

    if (data.astype(str).apply(lambda col: col.str.strip() == "")).any().any():
        raise ValueError("Some data is blank.")

    expected = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    if len(data) != 90 or data["category"].value_counts().to_dict() != expected:
        raise ValueError("The dataset needs exactly 30 requests per category.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["request"],
        data["category"],
        test_size=0.2,
        stratify=data["category"],
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test), data["category"].value_counts().to_dict()


if not DATA_FILE.exists():
    st.error("Could not find tickets.csv. Put it in the same folder as app.py.")
    st.stop()

try:
    csv_contents = DATA_FILE.read_text(encoding="utf-8")
    model, accuracy, test_count, counts = train_model(csv_contents)
except Exception as error:
    st.error(f"Your data needs fixing: {error}")
    st.stop()

st.subheader("Dataset Counts")
st.write(f"Total requests: 90")
st.write(f"Technology: {counts.get('Technology', 0)}")
st.write(f"Billing: {counts.get('Billing', 0)}")
st.write(f"Account Access: {counts.get('Account Access', 0)}")

st.subheader("Model Evaluation")
st.write(f"Test accuracy: {accuracy:.2%}")
st.write(f"Test examples: {test_count}")
st.caption("Accuracy measures performance on fictional test data, not confidence in an individual prediction.")

st.divider()

st.subheader("Classify a Support Request")

request = st.text_area(
    "Describe your problem:",
    height=150,
    placeholder="Example: My computer keeps freezing..."
)

if st.button("Classify Request"):
    if not request.strip():
        st.warning("Please enter a support request first.")
    else:
        prediction = model.predict([request.strip()])[0]
        st.success(f"Predicted Category: {prediction}")

st.subheader("Example Requests")
st.write("- My computer keeps freezing.")
st.write("- I was charged twice this month.")
st.write("- I forgot my password.")

st.subheader("How It Works")
st.write(
    "The app learns from fictional support requests. "
    "It uses TF-IDF to process text and Logistic Regression "
    "to predict which category best matches a new request."
)
