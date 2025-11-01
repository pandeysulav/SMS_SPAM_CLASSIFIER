import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

# -------------------------------------------------
# 1. NLTK data (quiet download – no system change)
# -------------------------------------------------
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

ps = PorterStemmer()

# -------------------------------------------------
# 2. Pre-processing (unchanged)
# -------------------------------------------------
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# -------------------------------------------------
# 3. Model loading (cached – unchanged)
# -------------------------------------------------
@st.cache_resource
def load_models():
    tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
    return tfidf, model

try:
    tfidf, model = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# -------------------------------------------------
# 4. Page config – only visual, no system impact
# -------------------------------------------------
st.set_page_config(
    page_title="Spam Detector",
    page_icon="magnifying glass",
    layout="centered",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------
# 5. Custom CSS (pure UI – no system change)
# -------------------------------------------------
st.markdown(
    """
    <style>
    .big-font {font-size: 3.5rem !important; font-weight: bold; text-align: center;}
    .spam   {color:#e63946; font-size:2.5rem; text-align:center;}
    .ham    {color:#2a9d8f; font-size:2.5rem; text-align:center;}
    .prob   {font-size:1.4rem; text-align:center; margin-top:1rem;}
    .footer {text-align:center; margin-top:3rem; color:#777;}
    </style>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------
# 6. Title & animation
# -------------------------------------------------
st.markdown("<div class='big-font