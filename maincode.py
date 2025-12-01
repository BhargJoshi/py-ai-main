import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import numpy as np

# --- 1. SAMPLE EMAIL DATASET (30 Emails) ---
# 1 = Spam, 0 = Not Spam (Ham)
# This small dataset is designed to demonstrate the concept. For real-world use, you would need thousands of emails.
data = {
    'Email': [
        # 15 Ham (Not Spam) Emails (0)
        "Meeting reminder for tomorrow at 10 AM in the conference room.",
        "Project update: The new feature is ready for testing.",
        "I attached the revised budget spreadsheet for your review.",
        "Can we reschedule our sync-up to Friday morning?",
        "Your package has been delivered successfully this afternoon.",
        "Did you see the latest news about the stock market performance?",
        "Thanks for the quick response. Everything looks good on my end.",
        "Please find the notes from yesterday's team meeting below.",
        "Welcome aboard! Here are your initial setup instructions.",
        "Lunch break starts at 1 PM today, join us in the kitchen.",
        "Just checking in on the status of your task list for Q4.",
        "Our annual holiday party is scheduled for December 15th.",
        "I need access to the shared drive, could you please grant it?",
        "Don't forget to submit your time sheets by the end of the day.",
        "Regarding the maintenance issue, it has been resolved.",

        # 15 Spam Emails (1)
        "WIN A FREE IPHONE NOW! Click this link immediately to claim your prize.",
        "URGENT: Your account has been suspended. Verify login credentials now.",
        "You have been selected for a secret inheritance from a foreign relative.",
        "Limited Time Offer! Buy one, get two free, only today.",
        "Congratulations! You won the lottery. Send bank details for transfer.",
        "Important security alert! Your password has expired, change it here.",
        "This is not a scam. We have amazing medical secrets for you.",
        "Make money fast from home! No experience required, guaranteed income.",
        "Act fast! The government grant expires in 24 hours.",
        "Exclusive membership offer! Reply STOP to unsubscribe from future messages.",
        "Dear Customer, your payment failed. Update credit card info to continue service.",
        "Cheap meds delivery worldwide. Discreet packaging guaranteed.",
        "Are you ready for shocking weight loss without dieting?",
        "Get rich quick scheme guaranteed to make you a millionaire by next week.",
        "Final warning: Pay outstanding fees immediately or face legal action."
    ],
    'Label': [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    ]
}

df = pd.DataFrame(data)

# --- 2. DATA SPLITTING (80% Train, 20% Test) ---
# X = Emails (features), y = Labels (target)
X = df['Email']
y = df['Label']

# Split data: 80% for training (train_size=0.8), 20% for testing.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define the classification pipeline:
# 1. CountVectorizer: Converts text into a matrix of token counts.
# 2. TfidfTransformer: Calculates Term Frequency-Inverse Document Frequency (TF-IDF) weights.
# 3. MultinomialNB: The classification model (Naive Bayes is great for text data).
text_clf = Pipeline([
    ('vect', CountVectorizer(stop_words='english')),
    ('tfidf', TfidfTransformer()),
    ('clf', MultinomialNB()),
])

# --- 3. MODEL TRAINING ---
print("--- Starting Model Training ---")
# Train the model using the training data (80% of the dataset)
text_clf.fit(X_train, y_train)
print("Model training complete.")

# --- 4. MODEL EVALUATION (Using the 20% test data) ---
print("\n--- Model Evaluation (20% Test Data) ---")
predictions = text_clf.predict(X_test)

print(f"Test Accuracy: {accuracy_score(y_test, predictions):.2f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("\nClassification Report:")
# Note: With only 6 test samples, the report might look perfect but is not representative
# of real-world performance.
print(classification_report(y_test, predictions, target_names=['Ham', 'Spam']))

# --- 5. INTERACTIVE CLASSIFIER ---
def classify_user_email(model):
    """
    Prompts the user for an email and predicts its classification (Spam or Ham).
    """
    print("\n" + "="*50)
    print("INTERACTIVE EMAIL CLASSIFIER")
    print("Type 'exit' or 'quit' to stop.")
    print("="*50)

    while True:
        try:
            input_email = input("\nEnter the email text you want to classify: \n> ")

            if input_email.lower() in ['exit', 'quit']:
                print("Exiting classifier. Goodbye!")
                break

            if not input_email.strip():
                print("Input cannot be empty. Please try again.")
                continue

            # Predict the label for the user input
            # The model expects an iterable (list/array) of strings, even for one email
            prediction = model.predict([input_email])

            # Predict the probability distribution (optional but useful)
            prediction_proba = model.predict_proba([input_email])

            label_map = {0: 'NOT SPAM (Ham)', 1: 'SPAM'}

            result = label_map[prediction[0]]

            # Extract probability for the predicted class
            prob = prediction_proba[0][prediction[0]] * 100

            print("\n" + "-"*30)
            print(f"CLASSIFICATION RESULT: {result}")
            print(f"Confidence: {prob:.2f}%")
            print("-"*30)

            # Suggest to the user why it was classified that way (based on keywords)
            if result == 'SPAM':
                print("💡 HINT: The model likely picked up on words related to urgency, money, or winning.")
            else:
                print("💡 HINT: The model found more neutral/work-related language.")

        except Exception as e:
            print(f"An error occurred: {e}. Please try again.")

# Execute the interactive function
if __name__ == '__main__':
    classify_user_email(text_clf)