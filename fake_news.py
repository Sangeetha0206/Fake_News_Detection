import pandas as pd
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# Add labels
fake['label'] = 0   # Fake
real['label'] = 1   # Real

# Combine datasets
data = pd.concat([fake, real])

# Use only text and label
data = data[['text', 'label']]

# Manual stopwords
STOPWORDS = {
    "the","is","in","and","to","of","a","for","on","with","as","by",
    "at","from","that","this","it","are","was","be","or","an"
}

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in STOPWORDS]
    return " ".join(words)

data['text'] = data['text'].apply(clean_text)

# Features & labels
X = data['text']
y = data['label']

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 1️⃣ Fake vs Real News Count
plt.figure(figsize=(5,4))
sns.countplot(x=data['label'])
plt.xticks([0,1], ['Fake', 'Real'])
plt.title("Fake vs Real News Count")
plt.show()

# 2️⃣ Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fake", "Real"],
            yticklabels=["Fake", "Real"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# 3️⃣ Accuracy Bar Chart
plt.figure(figsize=(4,4))
plt.bar(["Model Accuracy"], [accuracy])
plt.ylim(0,1)
plt.title("Model Accuracy")
plt.show()
