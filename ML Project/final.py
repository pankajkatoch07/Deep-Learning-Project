# -------------------- IMPORTS --------------------
import streamlit as st
import pandas as pd
import string
import time
import os
import base64

# Article extraction (try newspaper3k, fallback to requests+bs4)
try:
    from newspaper import Article
    _NEWSPAPER_AVAILABLE = True
except Exception:
    _NEWSPAPER_AVAILABLE = False
import requests
from bs4 import BeautifulSoup

from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0  # consistent language detection

# ML + DL imports
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="TrueSense | Smart Fake News Detector", page_icon="🧠", layout="wide")

# -------------------- STYLING --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap');
* { font-family: 'Poppins', sans-serif; }
.stApp {
    background: radial-gradient(circle at 25% 25%, #161a2b, #0d1117);
    color: #f5f5f5;
}
h1, h2, h3, h4 { font-weight: 600; letter-spacing: 0.5px; }
[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.7);
    backdrop-filter: blur(10px);
}
.stButton>button {
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 600;
    background: linear-gradient(135deg, #00c6ff, #0072ff);
    color: white;
    border: none;
}
.stButton>button:hover {
    transform: scale(1.04);
    background: linear-gradient(135deg, #0072ff, #00c6ff);
}
.block {
    background: rgba(255,255,255,0.06);
    border-radius: 15px;
    padding: 25px;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# -------------------- HEADER --------------------
st.markdown("""
<div style='text-align:center;'>
    <h1>🧠 TrueSense — Smart Fake News Detector</h1>
    <h3>Analyze. Detect. Trust the Truth.</h3>
</div>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
with st.sidebar:
    if os.path.exists("sidebar.jpg"):
        st.image("sidebar.jpg", width=120)
    st.title("⚙️ Quick Menu")
    menu = st.radio("Navigate", ["🏠 Overview", "🔍 Analyze News", "📊 Model Insights", "ℹ️ About"])
    st.markdown("---")
    st.markdown("**💡 Tip:** Paste a news link or headline to verify authenticity instantly.")
    # st.markdown("---")
    # st.markdown("**Links:**")
    # st.markdown("[Dataset](#) • [Project GitHub](#)")

# -------------------- HELPERS --------------------
def fetch_article_text(url):
    """Try to fetch article text. Prefer newspaper3k when available, else fallback."""
    if _NEWSPAPER_AVAILABLE:
        try:
            art = Article(url)
            art.download()
            art.parse()
            text = art.text
            if text and len(text) > 30:
                return text
        except Exception:
            pass
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        paragraphs = soup.find_all("p")
        text = "\n\n".join([p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True)])
        if text and len(text) > 30:
            return text
    except Exception:
        pass
    return ""

# -------------------- LOAD DATA --------------------
@st.cache_resource
def load_data():
    csv_path = "real_fake news.csv"
    if not os.path.exists(csv_path):
        st.error(f"Dataset not found: {csv_path}. Please ensure the CSV is in the app folder.")
        return pd.DataFrame(columns=["Text", "label"])
    df = pd.read_csv(csv_path)
    if 'Text' not in df.columns or 'label' not in df.columns:
        st.error("Dataset must contain 'Text' and 'label' columns.")
        return pd.DataFrame(columns=["Text", "label"])
    df['clean_text'] = df['Text'].apply(lambda x: str(x).lower().translate(str.maketrans('', '', string.punctuation)))
    return df

data = load_data()

# -------------------- TRAIN MODELS --------------------
@st.cache_resource
def train_models(df):
    if df.empty:
        tfidf = TfidfVectorizer(max_features=1500, stop_words='english')
        return None, None, tfidf, 0.0, 0.0
    tfidf = TfidfVectorizer(max_features=1500, stop_words='english')
    X = tfidf.fit_transform(df['clean_text'])
    y = df['label'].map({'Fake': 0, 'Real': 1})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))

    lr = LogisticRegression(max_iter=500)
    lr.fit(X_train, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_test))

    return rf, lr, tfidf, rf_acc, lr_acc

rf_model, lr_model, tfidf, rf_acc, lr_acc = train_models(data)

# -------------------- TRAIN CNN --------------------
@st.cache_resource
def train_cnn(df, max_words=5000, max_len=200):
    if df.empty:
        return None, None, max_len, 0.0
    y = df['label'].map({'Fake':0, 'Real':1}).values
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(df['clean_text'])
    X_seq = tokenizer.texts_to_sequences(df['clean_text'])
    X_pad = pad_sequences(X_seq, maxlen=max_len)
    X_train, X_test, y_train, y_test = train_test_split(X_pad, y, test_size=0.2, random_state=42)

    model = Sequential([
        Embedding(max_words, 64, input_length=max_len),
        Conv1D(64, 5, activation='relu'),
        GlobalMaxPooling1D(),
        Dense(64, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)
    cnn_acc = model.evaluate(X_test, y_test, verbose=0)[1]
    return model, tokenizer, max_len, cnn_acc

cnn_model, cnn_tokenizer, cnn_max_len, cnn_acc = train_cnn(data)

# -------------------- ANALYZER PAGE --------------------
if menu == "🔍 Analyze News":
    st.markdown("<div class='block'>", unsafe_allow_html=True)
    st.subheader("📰 Step 1: Input News")
    st.write("Paste a **headline**, **paragraph**, or even a **URL** below — TrueSense will handle the rest.")

    text_input = st.text_area("✍️ Enter news content:", placeholder="Type or paste news text here...", height=150)
    url_input = st.text_input("🔗 Or paste a news article URL:", placeholder="https://www.bbc.com/news/...")
    model_choice = st.selectbox("🧩 Choose Model", ["Logistic Regression", "Random Forest", "CNN (Deep Learning)"])
    start = st.button("🚀 Analyze Authenticity")

    if start:
        content = text_input

        if url_input.strip():
            extracted = fetch_article_text(url_input.strip())
            if extracted:
                content = extracted
                st.success("✅ Article content successfully extracted from the link!")
                st.text_area("📄 Extracted Content Preview:", content[:1000], height=150)
            else:
                st.error("❌ Could not extract article text from the URL. Please paste content manually.")
                st.stop()

        if not content.strip():
            st.warning("⚠️ Please provide either text or a valid URL.")
            st.stop()

        with st.spinner("Analyzing content... Please wait"):
            time.sleep(1.0)

        try:
            lang = detect(content)
        except Exception:
            lang = "unknown"

        clean_text = content.lower().translate(str.maketrans('', '', string.punctuation))

        prob = 0.0
        pred = 0
        acc = 0.0

        if model_choice == "Logistic Regression":
            vec = tfidf.transform([clean_text])
            pred = lr_model.predict(vec)[0]
            prob_arr = lr_model.predict_proba(vec)[0]
            prob = float(prob_arr[1] if pred == 1 else prob_arr[0])
            acc = lr_acc
        elif model_choice == "Random Forest":
            vec = tfidf.transform([clean_text])
            pred = rf_model.predict(vec)[0]
            prob_arr = rf_model.predict_proba(vec)[0]
            prob = float(prob_arr[1] if pred == 1 else prob_arr[0])
            acc = rf_acc
        else:
            seq = cnn_tokenizer.texts_to_sequences([clean_text])
            pad_seq = pad_sequences(seq, maxlen=cnn_max_len)
            prob = float(cnn_model.predict(pad_seq)[0][0])
            pred = 1 if prob >= 0.5 else 0
            acc = cnn_acc

        st.markdown("---")
        st.subheader("🧾 Result Summary")
        st.markdown(f"**🌐 Detected Language:** `{lang}`")
        st.markdown(f"**🤖 Model Used:** `{model_choice}`")
        st.markdown(f"**🎯 Confidence Score:** `{prob*100:.2f}%`")
        st.markdown(f"**📊 Model Accuracy:** `{acc*100:.2f}%`")

        if pred == 1:
            st.success("✅ Verdict: This article appears to be **RELIABLE / REAL**.")
            st.balloons()
        else:
            st.error("🚨 Verdict: This article appears to be **MISLEADING / FAKE**.")
            st.snow()

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------- FIXED OVERVIEW PAGE --------------------
elif menu == "🏠 Overview":
    # Try multiple image paths
    image_candidates = [
        "image.jpg",
        "./image.jpg",
        os.path.join(os.getcwd(), "image.jpg"),
        r"C:\Users\panka\OneDrive\Desktop\ML Project\image.jpg"
    ]

    img_src = None
    for p in image_candidates:
        if os.path.exists(p):
            ext = p.split(".")[-1].lower()
            mime = "image/png" if ext == "png" else "image/jpeg"
            with open(p, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()
            img_src = f"data:{mime};base64,{img_b64}"
            break

    if not img_src:
        img_src = "https://cdn.pixabay.com/photo/2020/07/01/12/58/artificial-intelligence-5359322_960_720.jpg"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
    .overview-container {{
        display: flex;
        flex-direction: row;
        align-items: center;
        justify-content: space-between;
        background: rgba(15, 23, 42, 0.7);
        border-radius: 20px;
        padding: 40px;
        box-shadow: 0 4px 25px rgba(0, 0, 0, 0.3);
        margin-top: 40px;
        margin-bottom: 50px;
        animation: fadeIn 1.2s ease-in-out;
    }}
    .overview-text {{
        flex: 1;
        padding-right: 40px;
        color: #d1d5db;
    }}
    .overview-text h2 {{
        font-weight: 700;
        font-size: 2.2rem;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 15px;
    }}
    .overview-list {{
        color: #a5b4fc;
        margin-top: 20px;
        font-size: 1rem;
        list-style-type: "✅ ";
        line-height: 1.8;
    }}
    .overview-image {{
        flex: 1;
        text-align: center;
    }}
    .overview-image img {{
        width: 90%;
        max-width: 400px;
        border-radius: 18px;
        box-shadow: 0 0 25px rgba(59,130,246,0.3);
        transition: transform 0.3s ease;
    }}
    .overview-image img:hover {{
        transform: scale(1.05);
    }}
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(30px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @media (max-width: 900px) {{
        .overview-container {{ flex-direction: column; padding: 24px; }}
        .overview-text {{ padding-right: 0; margin-bottom: 20px; text-align: center; }}
    }}
    </style>

    <div class="overview-container">
        <div class="overview-text">
            <h2>Welcome to TrueSense 🧠</h2>
            <p>A next-generation AI system that reads the news like a human — analyzing patterns, context, and credibility to help you decide what’s true.</p>
            <ul class="overview-list">
                <li>Paste a news <b>headline</b>, <b>paragraph</b>, or even a <b>URL</b>.</li>
                <li>TrueSense cleans, reads, and processes the information.</li>
                <li>Our AI model then predicts if the news is <b>Real</b> or <b>Fake</b>.</li>
            </ul>
        </div>
        <div class="overview-image">
            <img src="{img_src}" alt="AI News Analysis Image">
        </div>
    </div>
    """, unsafe_allow_html=True)

# -------------------- MODEL INSIGHTS --------------------
elif menu == "📊 Model Insights":
    st.markdown("<div class='block'>", unsafe_allow_html=True)
    st.markdown(f"**📈 Logistic Regression Accuracy:** {lr_acc*100:.2f}%")
    st.markdown(f"**🌲 Random Forest Accuracy:** {rf_acc*100:.2f}%")
    st.markdown(f"**🧬 CNN Model Accuracy:** {cnn_acc*100:.2f}%")
    st.markdown("</div>", unsafe_allow_html=True)

# -------------------- ABOUT --------------------
elif menu == "ℹ️ About":
    st.markdown("<div class='block'>", unsafe_allow_html=True)
    st.markdown("""
    ### About TrueSense  
    Built by **Pankaj Katoch** & **Anshul Thakur**  
    Powered by **Streamlit**, **TensorFlow**, and **Scikit-Learn**.  
    TrueSense is designed to empower digital readers — making misinformation detection accessible, fast, and multilingual.  
    """)
    st.markdown("</div>", unsafe_allow_html=True)
