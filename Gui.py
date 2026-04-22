import tkinter as tk
import joblib

# تحميل الموديلات
tfidf = joblib.load("tfidf.pkl")
nb_model = joblib.load("nb_model.pkl")
lr_model = joblib.load("lr_model.pkl")
dt_model = joblib.load("dt_model.pkl")
rf_model = joblib.load("rf_model.pkl")
svm_model = joblib.load("svm_model.pkl")

# ---------- GUI ----------
window = tk.Tk()
window.title("Spam Detection ")
window.geometry("500x400")
window.config(bg="#1e1e2f")

# Title
title = tk.Label(
    window,
    text="Spam Detector ",

    font=("Arial", 20, "bold"),
    bg="#1e1e2f",
    fg="white"
)
title.pack(pady=15)

# Input
entry = tk.Entry(window, width=40,   font=("Arial", 12))
entry.pack(pady=10)

# Result box
result = tk.Label(
    window,
    text="",
    font=("Arial", 12),
    bg="#1e1e2f",
    fg="white",
    justify="left"
)
result.pack(pady=20)

# Function
def predict():
    msg = entry.get()

    if msg.strip() == "":
        result.config(text="⚠ Please enter a message")
        return

    vec = tfidf.transform([msg])

    nb = "Spam" if nb_model.predict(vec)[0] else "Ham"
    lr = "Spam" if lr_model.predict(vec)[0] else "Ham"
    dt = "Spam" if dt_model.predict(vec)[0] else "Ham"
    rf = "Spam" if rf_model.predict(vec)[0] else "Ham"
    svm = "Spam" if svm_model.predict(vec)[0] else "Ham"

    result.config(text=f"""
Naive Bayes → {nb}
Logistic Regression → {lr}
Decision Tree → {dt}
Random Forest → {rf}
SVM → {svm}
""")

# Button
btn = tk.Button(
    window,
    text="Process",
    command=predict,
    font=("Arial", 12, "bold"),
    bg="#4CAF50",
    fg="white",
    padx=10,
    pady=5,
    cursor="hand2"
)
btn.pack(pady=10)

window.mainloop()
