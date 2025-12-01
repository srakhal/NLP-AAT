#!/usr/bin/env python3
"""
Simple Email Spam Detection Classifier
Usage: python3 classify.py "Your email text here"
"""

import sys
import pickle
import string
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
import nltk

# Download stopwords if not already downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Load the preprocessing function (same as in training)
def process(text):
    """Remove punctuation and stopwords, then tokenize"""
    nopunc = [char for char in text if char not in string.punctuation]
    nopunc = ''.join(nopunc)
    clean = [word for word in nopunc.split() if word.lower() not in stopwords.words('english')]
    return clean

def load_model_and_vectorizer():
    """Load the trained model and recreate vectorizer"""
    # Load the trained model
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # Load dataset to recreate vectorizer (needed for consistent feature mapping)
    dataset = pd.read_csv('dataset/emails.csv')
    
    # Create and fit vectorizer with same preprocessing as training
    vectorizer = CountVectorizer(analyzer=process)
    vectorizer.fit(dataset['text'])
    
    return model, vectorizer

def classify_email(text, model, vectorizer):
    """Classify email text as spam (1) or not spam (0)"""
    # Transform the text using the vectorizer
    text_vectorized = vectorizer.transform([text])
    
    # Make prediction
    prediction = model.predict(text_vectorized)[0]
    
    # Get prediction probability
    probability = model.predict_proba(text_vectorized)[0]
    
    return prediction, probability

def main():
    """Main function"""
    if len(sys.argv) < 2:
        print("Usage: python3 classify.py \"Your email text here\"")
        print("\nExample:")
        print('  python3 classify.py "Subject: Win a free prize! Click here now!"')
        sys.exit(1)
    
    # Get email text from command line arguments
    email_text = ' '.join(sys.argv[1:])
    
    # Load model and vectorizer
    try:
        model, vectorizer = load_model_and_vectorizer()
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Classify the email
    try:
        prediction, probability = classify_email(email_text, model, vectorizer)
        
        # Display results
        if prediction == 1:
            result = "SPAM"
            emoji = "🚫"
        else:
            result = "NOT SPAM"
            emoji = "✅"
        
        print(f"\n{emoji} Result: {result}")
        print(f"\nConfidence:")
        print(f"  Spam:     {probability[1]*100:.2f}%")
        print(f"  Not Spam: {probability[0]*100:.2f}%")
        
    except Exception as e:
        print(f"Error during classification: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

