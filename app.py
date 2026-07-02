import streamlit as st
import joblib
import re
import string

# Load model with full path
model = joblib.load(r'C:\Users\Sreenidhi\Desktop\fake-news-detection\archive\fake_news_model.pkl')
tfidf = joblib.load(r'C:\Users\Sreenidhi\Desktop\fake-news-detection\archive\tfidf_vectorizer.pkl')

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

st.title("📰 Fake News Detector")
st.write("Enter a news article below to check if it's real or fake!")

news = st.text_area("Paste your news here:", height=200)

if st.button("Check News"):
    if news.strip() == "":
        st.warning("Please enter some news text!")
    else:
        cleaned = clean_text(news)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized)[0]
        
        if prediction == 0:
            st.error(f"🔴 FAKE NEWS! Confidence: {round(probability[0]*100, 2)}%")
        else:
            st.success(f"🟢 REAL NEWS! Confidence: {round(probability[1]*100, 2)}%")