# 📰 Fake News Detection

A machine learning model that classifies news articles as real or fake, built using TF-IDF vectorization and Logistic Regression, trained on the ISOT fake news dataset. Deployed as an interactive web app with Streamlit.

## Features
- Classifies news text as **Real** or **Fake**
- TF-IDF vectorization for text feature extraction
- Logistic Regression classifier for prediction
- Simple, interactive Streamlit interface for testing custom headlines/articles

## Tech Stack
- **Language:** Python
- **ML:** scikit-learn (TF-IDF, Logistic Regression)
- **Deployment:** Streamlit
- **Dataset:** ISOT Fake News Dataset

## Project Structure
fake-news-detection/
├── app.py                  # Streamlit app
├── fake_news_model.pkl      # Trained Logistic Regression model
└── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer

## Dataset
This project uses the ISOT Fake News Dataset (`Fake.csv` and `True.csv`), which is too large to host directly in this repo.

Download it here: [ISOT Fake News Dataset](https://www.uvic.ca/ecs/ece/isot/datasets/fake-news/index.php)

After downloading, place `Fake.csv` and `True.csv` in the project's root folder before running the app.

## How It Works
1. News text is cleaned and transformed using the trained TF-IDF vectorizer
2. The vectorized text is passed to the Logistic Regression model
3. The model outputs a prediction: Real or Fake

## Setup
```bash
git clone https://github.com/Sreenidhi1628/fake-news-detection.git
cd fake-news-detection
pip install -r requirements.txt
streamlit run app.py
```

## Future Improvements
- Experiment with deep learning models (LSTM, BERT) for improved accuracy
- Add confidence scores to predictions
- Support for detecting fake news in regional Indian languages
