import streamlit as st
import joblib
import re
import string
from PIL import Image

st.set_page_config(page_title="SMS Spam Detector", layout="centered")

try:
    image = Image.open("spam.jpg")
    st.image(image, use_container_width=False)
except FileNotFoundError:
    st.warning("Image file 'spam.jpg' not found.")

st.markdown(
    """
    <style>
    img {
        display: block;
        margin-left: auto;
        margin-right: auto;
    }
    </style>
    """,
    unsafe_allow_html=True)

bow_vectorizer = joblib.load("bow_vectorizer.pkl")
spam_model = joblib.load("spam_classifier_lr.pkl")

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text
def predict_spam(message):
    clean_text = preprocess_text(message)
    vector = bow_vectorizer.transform([clean_text])
    
    prediction = spam_model.predict(vector)[0]
    probability = spam_model.predict_proba(vector).max()
    
    return prediction, probability

st.set_page_config(page_title="Spam Detector", layout="centered")

st.title("Spam Detection and Analyzer App")
st.write("Enter a message below to check whether it is **Spam** or **Not Spam**.")

user_input = st.text_area("Enter SMS message:", height=150)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message to classify.")
    else:
        label, confidence = predict_spam(user_input)
        
        if label == "spam":
            st.error("Prediction: **SPAM**")
        else:
            st.success("Prediction: **NOT SPAM (HAM)**")
        
        st.write(f"**Confidence:** {confidence * 100:.2f}%")

st.markdown("---")
st.markdown("""
Developed by Ayush Anand  
Capstone Project 2 (IITG Course)  
Model: BoW + Logistic Regression
""")