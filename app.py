import streamlit as st
import joblib
import string

# --- PREPROCESSING FUNCTION ---
def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

def assign_priority(text):
    text = clean_text(text)
    if any(word in text for word in ['urgent', 'down', 'failure', 'crash', 'error']):
        return 'High'
    elif any(word in text for word in ['issue', 'problem', 'not working', 'slow']):
        return 'Medium'
    else:
        return 'Low'

# --- LOAD SAVED MODEL ---
@st.cache_resource
def load_prediction_assets():
    # Load the files we saved in the notebook
    model = joblib.load('support_ticket_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    return model, vectorizer

# Page Setup
st.set_page_config(page_title="Support Classifier", page_icon="🎫")
st.title("🎫 Ticket Classification System")

try:
    model, vectorizer = load_prediction_assets()
    
    ticket_text = st.text_area("Describe the issue:", height=150)

    if st.button("Predict"):
        if ticket_text:
            # 1. Vectorize and Predict Category
            cleaned_input = clean_text(ticket_text)
            vec_input = vectorizer.transform([cleaned_input])
            category = model.predict(vec_input)[0]
            
            # 2. Rule-based Priority
            priority = assign_priority(ticket_text)
            
            # Display
            st.divider()
            c1, c2 = st.columns(2)
            c1.metric("Predicted Category", category)
            
            color = "red" if priority == "High" else "orange" if priority == "Medium" else "green"
            c2.markdown(f"**Priority Level:** :{color}[{priority}]")
        else:
            st.warning("Please enter ticket details.")

except FileNotFoundError:
    st.error("Model files not found! Please run the 'joblib.dump' code in your notebook first.")