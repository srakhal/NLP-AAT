#!/usr/bin/env python3
"""
Flask web application for Email Spam Detection
"""

from flask import Flask, render_template, request, jsonify
import pickle
import string
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from nltk.corpus import stopwords
import nltk
import os

app = Flask(__name__)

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

# Global variables for model, vectorizer, and statistics
model = None
vectorizer = None
model_stats = None

def load_model_and_vectorizer():
    """Load the trained model and recreate vectorizer"""
    global model, vectorizer
    
    if model is None or vectorizer is None:
        # Load the trained model
        model_path = os.path.join('models', 'model.pkl')
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        # Load dataset to recreate vectorizer (needed for consistent feature mapping)
        dataset_path = os.path.join('dataset', 'emails.csv')
        dataset = pd.read_csv(dataset_path)
        
        # Create and fit vectorizer with same preprocessing as training
        vectorizer = CountVectorizer(analyzer=process)
        vectorizer.fit(dataset['text'])
        
        print("Model and vectorizer loaded successfully!")

def calculate_model_statistics():
    """Calculate model statistics on test set"""
    global model_stats, model, vectorizer
    
    if model_stats is not None:
        return model_stats
    
    # Ensure model and vectorizer are loaded
    load_model_and_vectorizer()
    
    if model is None or vectorizer is None:
        return None
    
    try:
        # Load dataset
        dataset_path = os.path.join('dataset', 'emails.csv')
        dataset = pd.read_csv(dataset_path)
        dataset.drop_duplicates(inplace=True)
        
        # Prepare data (same as training)
        message = vectorizer.transform(dataset['text'])
        
        # Split data (same random_state as training: 0)
        X_train, X_test, y_train, y_test = train_test_split(
            message, dataset['spam'], test_size=0.20, random_state=0
        )
        
        # Make predictions on test set
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred) * 100
        precision = precision_score(y_test, y_pred, average='weighted') * 100
        recall = recall_score(y_test, y_pred, average='weighted') * 100
        f1 = f1_score(y_test, y_pred, average='weighted') * 100
        
        # Per-class metrics
        precision_spam = precision_score(y_test, y_pred, pos_label=1) * 100
        recall_spam = recall_score(y_test, y_pred, pos_label=1) * 100
        f1_spam = f1_score(y_test, y_pred, pos_label=1) * 100
        
        precision_not_spam = precision_score(y_test, y_pred, pos_label=0) * 100
        recall_not_spam = recall_score(y_test, y_pred, pos_label=0) * 100
        f1_not_spam = f1_score(y_test, y_pred, pos_label=0) * 100
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Dataset info
        total_samples = len(dataset)
        train_samples = X_train.shape[0]
        test_samples = X_test.shape[0]
        spam_count = dataset['spam'].sum()
        not_spam_count = len(dataset) - spam_count
        
        model_stats = {
            'accuracy': round(accuracy, 2),
            'precision': round(precision, 2),
            'recall': round(recall, 2),
            'f1_score': round(f1, 2),
            'precision_spam': round(precision_spam, 2),
            'recall_spam': round(recall_spam, 2),
            'f1_spam': round(f1_spam, 2),
            'precision_not_spam': round(precision_not_spam, 2),
            'recall_not_spam': round(recall_not_spam, 2),
            'f1_not_spam': round(f1_not_spam, 2),
            'confusion_matrix': {
                'true_negative': int(tn),
                'false_positive': int(fp),
                'false_negative': int(fn),
                'true_positive': int(tp)
            },
            'dataset_info': {
                'total_samples': int(total_samples),
                'train_samples': int(train_samples),
                'test_samples': int(test_samples),
                'spam_count': int(spam_count),
                'not_spam_count': int(not_spam_count),
                'spam_percentage': float(round((spam_count / total_samples) * 100, 2)),
                'not_spam_percentage': float(round((not_spam_count / total_samples) * 100, 2))
            }
        }
        
        return model_stats
        
    except Exception as e:
        print(f"Error calculating statistics: {e}")
        return None

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/statistics', methods=['GET'])
def statistics():
    """Get model statistics"""
    try:
        load_model_and_vectorizer()
        stats = calculate_model_statistics()
        
        if stats is None:
            return jsonify({'error': 'Could not calculate statistics'}), 500
        
        return jsonify(stats)
        
    except Exception as e:
        return jsonify({
            'error': f'Error getting statistics: {str(e)}'
        }), 500

@app.route('/classify', methods=['POST'])
def classify():
    """Classify email text as spam or not spam"""
    try:
        # Load model if not already loaded
        load_model_and_vectorizer()
        
        # Get email text from request
        data = request.get_json()
        email_text = data.get('text', '').strip()
        
        if not email_text:
            return jsonify({
                'error': 'Please provide email text'
            }), 400
        
        # Transform the text using the vectorizer
        text_vectorized = vectorizer.transform([email_text])
        
        # Make prediction
        prediction = model.predict(text_vectorized)[0]
        
        # Get prediction probability
        probability = model.predict_proba(text_vectorized)[0]
        
        # Prepare response
        result = {
            'prediction': 'spam' if prediction == 1 else 'not_spam',
            'spam_probability': float(probability[1] * 100),
            'not_spam_probability': float(probability[0] * 100),
            'confidence': float(max(probability) * 100)
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'error': f'Error during classification: {str(e)}'
        }), 500

if __name__ == '__main__':
    # Load model on startup
    load_model_and_vectorizer()
    port = 5001  # Using port 5001 since 5000 is often in use on macOS
    print(f"\n{'='*60}")
    print(f"  Email Spam Detection Web Server")
    print(f"{'='*60}")
    print(f"  Server running at: http://localhost:{port}")
    print(f"  Press Ctrl+C to stop the server")
    print(f"{'='*60}\n")
    app.run(debug=True, host='0.0.0.0', port=port)

