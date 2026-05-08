import pandas as pd

# Load dataset
df = pd.read_csv("data/spam.csv", encoding="latin-1")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# Keep only required columns (depends on dataset)
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

print("\nClass Distribution:")
print(df['label'].value_counts())

# Convert labels to numeric
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Remove duplicates and null values
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# -----------------------------------
# TF-IDF Vectorization
# -----------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(stop_words='english')
X = tfidf.fit_transform(df['message'])
y = df['label']

# -----------------------------------
# Train/Test Split
# -----------------------------------

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------
# Train Naive Bayes Model
# -----------------------------------

from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X_train, y_train)

# -----------------------------------
# Evaluation
# -----------------------------------

from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------------
# Save Model and Vectorizer
# -----------------------------------

import pickle

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))

print("\nModel and vectorizer saved successfully.")

# -------------------------------
# Test with sample messages
# -------------------------------

sample_messages = [
    "Congratulations! You won a free prize",
    "Hey bro, are we meeting tomorrow?",
    "Free entry in 2 a weekly competition",
    "Can you send me the assignment?"
]

for msg in sample_messages:
    vec = tfidf.transform([msg])
    pred = model.predict(vec)[0]
    result = "SPAM" if pred == 1 else "HAM"
    print(f"\nMessage: {msg}")
    print(f"Prediction: {result}")
    print("-" * 40)

# -------------------------------
# Manual User Testing
# -------------------------------

while True:
    user_input = input("\nEnter a message (type 'exit' to stop): ")

    if user_input.lower() == "exit":
        break

    vector = tfidf.transform([user_input])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")