# Email Spam Detection Web Application

A simple and beautiful web interface for classifying emails as spam or not spam using the trained machine learning model.

## Features

- 🎨 Modern, responsive web interface
- ⚡ Real-time email classification
- 📊 Confidence scores for both spam and not-spam predictions
- 🚀 Easy to use - just paste email text and click classify

## How to Run

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the Flask server**:
   ```bash
   python3 app.py
   ```

3. **Open your web browser** and navigate to:
   ```
   http://localhost:5001
   ```

4. **Enter email text** in the text area and click "Classify Email"

5. **View the results** - The app will show:
   - Whether the email is SPAM or NOT SPAM
   - Confidence percentages for both categories
   - Visual progress bars

## Usage Tips

- You can paste entire email content including subject line
- Use Ctrl+Enter (or Cmd+Enter on Mac) to quickly classify
- The model uses the same preprocessing as training, so results are consistent

## Files

- `app.py` - Flask backend server
- `templates/index.html` - Frontend web interface
- `models/model.pkl` - Trained spam detection model
- `models/vectorizer.pkl` - Text vectorizer (recreated from dataset)

## Example Emails to Test

**Spam Example:**
```
Subject: Win a free prize!
Click here to claim your reward now! Limited time offer!
```

**Not Spam Example:**
```
Subject: Meeting tomorrow
Hi, just wanted to remind you about our meeting tomorrow at 2pm.
See you there!
```

