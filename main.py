import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ---------- LOAD DATA ----------
df = pd.read_csv(r"G:\مارى\بروجكت\Spam project\spam.csv", encoding="latin-1")

df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# ---------- TEXT VECTORIZATION ----------
tfidf = TfidfVectorizer(stop_words='english')
X = tfidf.fit_transform(df['message'])
y = df['label']

# ---------- TRAIN TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------- FUNCTION TO TRAIN + EVALUATE ----------
def train_model(model, name):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"{name} Accuracy: {acc:.2f}")
    return model, acc

# ---------- MODELS ----------
nb_model, nb_acc = train_model(MultinomialNB(), "Naive Bayes")
lr_model, lr_acc = train_model(LogisticRegression(max_iter=1000), "Logistic Regression")
dt_model, dt_acc = train_model(DecisionTreeClassifier(), "Decision Tree")
rf_model, rf_acc = train_model(RandomForestClassifier(n_estimators=200), "Random Forest")
svm_model, svm_acc = train_model(SVC(kernel='linear', C=1.0), "SVM")

# ---------- BEST MODEL ----------
print("\n📊 Model Comparison")
print("-------------------")

best_model = "Logistic Regression" if lr_acc > nb_acc else "Naive Bayes"
print("🏆 Best Model:", best_model)

# ---------- TEST SAMPLE ----------
msg = ["Congratulations! you won a free prize"]
msg_vec = tfidf.transform(msg)

print("\n📩 Sample Prediction:", msg[0])
print("Naive Bayes:", "Spam" if nb_model.predict(msg_vec)[0] else "Ham")
print("Logistic Regression:", "Spam" if lr_model.predict(msg_vec)[0] else "Ham")
print("Decision Tree:", "Spam" if dt_model.predict(msg_vec)[0] else "Ham")
print("Random Forest:", "Spam" if rf_model.predict(msg_vec)[0] else "Ham")
print("SVM:", "Spam" if svm_model.predict(msg_vec)[0] else "Ham")

# ---------- SAVE MODELS ----------
joblib.dump(tfidf, "tfidf.pkl")
joblib.dump(nb_model, "nb_model.pkl")
joblib.dump(lr_model, "lr_model.pkl")
joblib.dump(dt_model, "dt_model.pkl")
joblib.dump(rf_model, "rf_model.pkl")
joblib.dump(svm_model, "svm_model.pkl")
