#!/usr/bin/env python3
"""
Email Spam Detection Classifier
Simple script to classify email text as spam or not spam
"""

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
    nltk.download('stopwords')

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
    """Main function to run the classifier"""
    print("=" * 60)
    print("  EMAIL SPAM DETECTION CLASSIFIER")
    print("=" * 60)
    print()
    
    # Load model and vectorizer
    print("Loading model and vectorizer...")
    try:
        model, vectorizer = load_model_and_vectorizer()
        print("✓ Model loaded successfully!")
        print()
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Interactive mode
    print("Enter email text to classify (or 'quit' to exit):")
    print("-" * 60)
    
    while True:
        print()
        user_input = input("Email text: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nThank you for using Email Spam Detection!")
            break
        
        if not user_input:
            print("Please enter some text.")
            continue
        
        try:
            # Classify the email
            prediction, probability = classify_email(user_input, model, vectorizer)
            
            # Display results
            print()
            print("=" * 60)
            print("  CLASSIFICATION RESULT")
            print("=" * 60)
            
            if prediction == 1:
                result = "SPAM"
                emoji = "🚫"
                color_start = "\033[91m"  # Red
            else:
                result = "NOT SPAM"
                emoji = "✅"
                color_start = "\033[92m"  # Green
            
            color_end = "\033[0m"  # Reset color
            
            print(f"\n{color_start}{emoji} Result: {result}{color_end}")
            print(f"\nConfidence:")
            print(f"  Spam:     {probability[1]*100:.2f}%")
            print(f"  Not Spam: {probability[0]*100:.2f}%")
            print()
            print("=" * 60)
            
        except Exception as e:
            print(f"Error during classification: {e}")

if __name__ == "__main__":
    main()

