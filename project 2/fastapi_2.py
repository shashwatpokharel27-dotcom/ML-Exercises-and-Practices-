from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from scipy.sparse import hstack
import joblib
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ---------------- Load models & resources ---------------- #
l_model = joblib.load("models/sentiment_model.pkl")
l_tfidf = joblib.load("models/tfidf.pkl")
dummy_cols = joblib.load("dummy_columns.pkl")

# ---------------- FastAPI instance ---------------- #
app = FastAPI(title="Fashion Review Sentiment API")

# ---------------- Request Schema ---------------- #
class Review(BaseModel):
    reviewText: str
    size: str
    color: str
    verified: int
    review_length: int
    summary_length: int
    year: int

# ---------------- Text cleaning function ---------------- #
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join([w for w in text.split() if w not in stop_words])
    return text

# ---------------- Prediction endpoint ---------------- #
@app.post("/predict")
def predict_sentiment(review: Review):
    # 1️⃣ Clean text
    clean_review = clean_text(review.reviewText)
    X_text = l_tfidf.transform([clean_review])

    # 2️⃣ Numeric features
    numeric_vals = pd.DataFrame([[review.verified, review.review_length, review.summary_length, review.year]],
                                columns=['verified','review_length','summary_length','year'])

    # 3️⃣ Categorical features
    cat_df = pd.DataFrame([[review.size, review.color]], columns=['size','color'])
    new_dummies = pd.get_dummies(cat_df, drop_first=True)
    new_dummies = new_dummies.reindex(columns=dummy_cols, fill_value=0)

    # 4️⃣ Combine features
    X_final = hstack([X_text, new_dummies, numeric_vals])

    # 5️⃣ Predict
    prediction = l_model.predict(X_final)

    return {"sentiment": int(prediction[0])}