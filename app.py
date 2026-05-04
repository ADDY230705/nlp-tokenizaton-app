# ============================================================
#  SENTIMENT ANALYSIS — STREAMLIT WEB APP (DEPLOYMENT READY)
#  Course  : 21CSE356T – Natural Language Processing
#  Dept    : Computational Intelligence, SRMIST
# ============================================================
#
#  LOCAL RUN:
#  1. pip install -r requirements.txt
#  2. streamlit run app.py
#
#  DEPLOY TO STREAMLIT CLOUD:
#  1. Push all files to GitHub
#  2. Go to https://share.streamlit.io
#  3. Connect repo and deploy
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import re
import nltk
import os
import html
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="NLP Sentiment Analyzer | SRMIST",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── NLTK Setup (Works locally + on Streamlit Cloud) ──────────
@st.cache_resource
def download_nltk_data():
    packages = [
        'punkt',
        'punkt_tab',
        'stopwords',
        'wordnet',
        'averaged_perceptron_tagger',
        'averaged_perceptron_tagger_eng',
        'omw-1.4'
    ]
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

download_nltk_data()

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score)
from sklearn.preprocessing import LabelEncoder
from wordcloud import WordCloud

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f2e 0%, #0f1117 100%);
        border-right: 1px solid #2d3748;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e2640 0%, #161c30 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 6px 0;
    }
    .metric-card h2 { color: #e8c86d; font-size: 2.2rem; margin: 0; }
    .metric-card p  { color: #8892b0; font-size: 0.85rem; margin: 4px 0 0; }
    .section-header {
        background: linear-gradient(90deg, #1e2640, transparent);
        border-left: 4px solid #e8c86d;
        padding: 10px 16px;
        border-radius: 0 8px 8px 0;
        margin: 18px 0 12px;
    }
    .section-header h3 { color: #e8e6f0; margin: 0; font-size: 1.05rem; }
    .result-positive {
        background: linear-gradient(135deg, #1a3a2a, #0f2a1a);
        border: 2px solid #4caf50;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .result-negative {
        background: linear-gradient(135deg, #3a1a1a, #2a0f0f);
        border: 2px solid #f44336;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .result-neutral {
        background: linear-gradient(135deg, #2a2a1a, #1a1a0f);
        border: 2px solid #ff9800;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }
    .tag-green  { background:#1a3a2a; color:#4caf50; border:1px solid #4caf50; }
    .tag-red    { background:#3a1a1a; color:#f44336; border:1px solid #f44336; }
    .tag-orange { background:#2a2010; color:#ff9800; border:1px solid #ff9800; }
    .tag-blue   { background:#0a1a3a; color:#4fc3f7; border:1px solid #4fc3f7; }
    .token-box {
        background: #1a1f2e;
        border: 1px solid #2d3748;
        border-radius: 6px;
        padding: 12px;
        font-family: monospace;
        font-size: 0.82rem;
        color: #a0aec0;
        word-break: break-all;
    }
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── SAMPLE DATASET ───────────────────────────────────────────
SAMPLE_DATA = {
    'rating': [5,5,5,5,5,4,4,4,4,1,1,1,1,2,2,2,3,3,3,3,
               5,5,1,1,3,4,2,5,1,3,4,5,2,3,1,5,4,2,3,5],
    'review': [
        "Absolutely love this product! Works perfectly and fast delivery.",
        "Best purchase ever! Highly recommend to everyone.",
        "Fantastic quality, exceeded all my expectations completely.",
        "Outstanding product, my whole family loves it so much.",
        "Amazing! Will definitely order again. Five stars all the way.",
        "Good product overall, minor packaging issue but nothing serious.",
        "Pretty good item. Does what it says. Satisfied customer.",
        "Nice product, happy with it. Good value for money overall.",
        "Solid product with good build quality and nice packaging.",
        "Terrible product. Stopped working after 2 days. Complete waste.",
        "Very disappointed. Quality is extremely poor. Never buying again.",
        "Worst purchase of my life. Total scam. Avoid at all costs.",
        "Pathetic quality. Broke within a week. Very angry and upset.",
        "Substandard product. Customer service also very unhelpful indeed.",
        "Really bad experience. Product looks nothing like the photo.",
        "Do not buy this! It is a total scam and waste of hard earned money.",
        "It is okay, not great but not bad either. Average product.",
        "Neither good nor bad. Just an average experience overall.",
        "Works fine but nothing extraordinary about it honestly speaking.",
        "Decent enough for the price I paid. Nothing special though.",
        "Brilliant product! Super fast shipping and great packaging too.",
        "Wow, absolutely amazing! Best product on this entire platform.",
        "Horrible. Arrived damaged and customer care ignored my complaint.",
        "Not what I expected at all. Build feels very cheap and fragile.",
        "It is alright. Could be better for the price honestly.",
        "Quite happy with the purchase. Good quality for the price.",
        "Not satisfied. Expected much better quality for this price point.",
        "Exceeded expectations! Great product, fast shipping, well packed.",
        "Useless product. Broke on first use. Absolute waste of money.",
        "Average product. Not impressed but not too disappointed either.",
        "Works as described. Happy with this purchase overall.",
        "Love it! Exactly what I needed. Perfect in every single way.",
        "Poor quality materials. Feels cheap. Would not recommend to anyone.",
        "Okay product. Gets the job done but nothing to write home about.",
        "Absolute garbage. Do not waste your money on this trash product.",
        "Perfect! Exactly as described. Very fast delivery. Love it.",
        "Good quality and fair price. Recommended for everyday use.",
        "Disappointing quality. Expected much better for the price.",
        "Average experience. Product is okay but packaging was damaged.",
        "Incredible product! Exceeded my expectations in every single way."
    ]
}

SAMPLE_DATA['rating'].extend([5, 2, 4, 1, 5, 2, 4, 1])
SAMPLE_DATA['review'].extend([
    "Battery is excellent and the screen looks perfect, but delivery was late.",
    "Camera quality is bad and the product feels fragile.",
    "Product acha hai and price is worth it, but packaging was damaged.",
    "Delivery bahut late thi and customer service was unhelpful.",
    "Nalla quality and fast shipping, very happy with the price.",
    "Bagundi anukunna but nanyata baaledu and return support was slow.",
    "Great value, durable build, and helpful seller response.",
    "Overpriced product, poor material, and damaged package."
])

# ── PREPROCESSING ────────────────────────────────────────────
@st.cache_resource
def get_nlp_tools():
    lemmatizer  = WordNetLemmatizer()
    stop_words  = set(stopwords.words('english'))
    negations   = {'no','not','never','neither','nor','none',
                   'nobody','nothing','nowhere','hardly','barely'}
    stop_words -= negations
    return lemmatizer, stop_words

def get_wordnet_pos(tag):
    if tag.startswith('J'): return 'a'
    if tag.startswith('V'): return 'v'
    if tag.startswith('R'): return 'r'
    return 'n'

def preprocess_text(text):
    lemmatizer, stop_words = get_nlp_tools()
    text   = normalize_multilingual_text(text)
    text   = re.sub(r'[^a-zA-Z\s]', '', text)
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    try:
        tagged     = pos_tag(tokens)
        lemmatized = [lemmatizer.lemmatize(w, get_wordnet_pos(t)) for w, t in tagged]
    except Exception:
        lemmatized = tokens
    return ' '.join(lemmatized)

def map_sentiment(rating):
    if rating >= 4: return 'Positive'
    if rating <= 2: return 'Negative'
    return 'Neutral'

# Aspect-Based Multilingual Sentiment Analysis
ASPECT_KEYWORDS = {
    'Product Quality': ['quality', 'material', 'build', 'durable', 'durability',
                        'defect', 'broken', 'damage', 'damaged', 'cheap',
                        'sturdy', 'fragile', 'finish'],
    'Price / Value': ['price', 'cost', 'value', 'money', 'worth', 'expensive',
                      'cheap', 'affordable', 'budget', 'overpriced', 'deal'],
    'Delivery / Shipping': ['delivery', 'shipping', 'ship', 'delivered', 'late',
                            'fast', 'delay', 'package', 'packaging', 'courier',
                            'arrived'],
    'Customer Service': ['service', 'support', 'refund', 'return', 'replacement',
                         'care', 'seller', 'response', 'complaint', 'helpful'],
    'Usability / Performance': ['work', 'works', 'working', 'performance',
                                'speed', 'fast', 'slow', 'easy', 'use',
                                'install', 'battery', 'camera', 'sound',
                                'screen'],
    'Design / Appearance': ['design', 'look', 'looks', 'style', 'color',
                            'colour', 'photo', 'size', 'fit', 'appearance']
}

MULTILINGUAL_NORMALIZATION = {
    'bahut badhiya': 'great', 'delivery late': 'late delivery', 'der se': 'late',
    'romba nalla': 'great', 'chala bagundi': 'great', 'late ah': 'late',
    'acha': 'good', 'accha': 'good', 'achha': 'good', 'badhiya': 'good',
    'mast': 'great', 'bekar': 'bad', 'kharab': 'bad', 'ghatiya': 'terrible',
    'bakwas': 'terrible', 'mehenga': 'expensive', 'mahenga': 'expensive',
    'sasta': 'cheap', 'daam': 'price', 'paisa': 'money', 'paise': 'money',
    'jaldi': 'fast', 'seva': 'service', 'madad': 'support', 'wapas': 'return',
    'nalla': 'good', 'mosam': 'bad', 'kevalam': 'terrible', 'vilai': 'price',
    'selavu': 'cost', 'tharam': 'quality', 'sevai': 'service',
    'bagundi': 'good', 'baaledu': 'bad', 'chetta': 'terrible',
    'dhara': 'price', 'nanyata': 'quality', 'alasyam': 'late',
    'bueno': 'good', 'malo': 'bad', 'excelente': 'excellent',
    'mauvais': 'bad', 'bon': 'good'
}

LANGUAGE_MARKERS = {
    'English': {'good', 'bad', 'quality', 'delivery', 'price', 'service'},
    'Hindi/Hinglish': {'acha', 'accha', 'achha', 'badhiya', 'bekar', 'kharab',
                       'ghatiya', 'paisa', 'mehenga'},
    'Tamil Romanized': {'nalla', 'mosam', 'kevalam', 'vilai', 'tharam', 'sevai'},
    'Telugu Romanized': {'bagundi', 'baaledu', 'chetta', 'dhara', 'nanyata',
                         'alasyam'}
}

POSITIVE_LEXICON = {
    'good', 'great', 'excellent', 'amazing', 'love', 'loved', 'best', 'perfect',
    'fast', 'happy', 'satisfied', 'recommend', 'worth', 'durable', 'sturdy',
    'helpful', 'easy', 'smooth', 'brilliant', 'fantastic', 'outstanding',
    'nice', 'solid'
}

NEGATIVE_LEXICON = {
    'bad', 'terrible', 'poor', 'worst', 'waste', 'broken', 'damage', 'damaged',
    'cheap', 'late', 'slow', 'expensive', 'overpriced', 'disappointed', 'angry',
    'scam', 'fragile', 'unhelpful', 'horrible', 'useless', 'garbage',
    'pathetic'
}

NEGATION_TERMS = {'no', 'not', 'never', 'neither', 'hardly', 'barely', 'nothing'}

def normalize_multilingual_text(text):
    normalized = str(text).lower()
    normalized = re.sub(r'http\S+|www\S+', ' ', normalized)
    for source, target in sorted(MULTILINGUAL_NORMALIZATION.items(),
                                 key=lambda item: len(item[0]), reverse=True):
        normalized = re.sub(rf'\b{re.escape(source)}\b', target, normalized)
    normalized = re.sub(r'[^a-zA-Z\s.!?,;]', ' ', normalized)
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    return normalized

def detect_supported_languages(text):
    lower_text = str(text).lower()
    found = []
    for language, markers in LANGUAGE_MARKERS.items():
        if any(re.search(rf'\b{re.escape(marker)}\b', lower_text) for marker in markers):
            found.append(language)
    return found or ['English/Unknown']

def split_opinion_units(text):
    normalized = normalize_multilingual_text(text)
    units = [u.strip() for u in re.split(r'[.!?;,]|\bbut\b|\bhowever\b|\balthough\b',
                                         normalized) if u.strip()]
    return units or [normalized]

def find_aspects_in_unit(unit):
    matches = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(re.search(rf'\b{re.escape(keyword)}\b', unit) for keyword in keywords):
            matches.append(aspect)
    return matches

def score_opinion_unit(unit):
    words = re.findall(r'[a-zA-Z]+', unit)
    score = 0
    evidence = []
    for idx, word in enumerate(words):
        polarity = 0
        if word in POSITIVE_LEXICON:
            polarity = 1
        elif word in NEGATIVE_LEXICON:
            polarity = -1
        if polarity:
            window = words[max(0, idx - 3):idx]
            negated = any(w in NEGATION_TERMS for w in window)
            if negated:
                polarity *= -1
            score += polarity
            evidence.append({
                'term': word,
                'polarity': 'positive' if polarity > 0 else 'negative',
                'reason': 'negation-adjusted lexical cue' if negated else 'lexical cue'
            })
    return score, evidence

def label_from_score(score, fallback=None):
    if score > 0: return 'Positive'
    if score < 0: return 'Negative'
    return fallback or 'Neutral'

# ── MODEL TRAINING ───────────────────────────────────────────
@st.cache_resource
def train_models(data_hash, df):
    df = df.copy()
    df['sentiment']      = df['rating'].apply(map_sentiment)
    df['cleaned_review'] = df['review'].apply(preprocess_text)

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                            min_df=1, sublinear_tf=True)
    X = tfidf.fit_transform(df['cleaned_review'])
    le = LabelEncoder()
    y  = le.fit_transform(df['sentiment'])

    try:
        from imblearn.over_sampling import SMOTE
        min_class = min(np.bincount(y))
        k = max(1, min(3, min_class - 1))
        smote = SMOTE(random_state=42, k_neighbors=k)
        X_res, y_res = smote.fit_resample(X, y)
    except Exception:
        X_res, y_res = X, y

    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

    models = {
        'Naive Bayes':         MultinomialNB(alpha=0.5),
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        'SVM':                 CalibratedClassifierCV(
                                    LinearSVC(C=1.0, max_iter=2000, random_state=42),
                                    cv=3
                                )
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            'model':    model,
            'accuracy': accuracy_score(y_test, y_pred),
            'f1':       f1_score(y_test, y_pred, average='macro', zero_division=0),
            'y_pred':   y_pred,
            'report':   classification_report(y_test, y_pred,
                            target_names=le.classes_, zero_division=0,
                            output_dict=True)
        }
    return tfidf, le, results, y_test, df

def predict_sentiment(text, tfidf, le, model):
    cleaned  = preprocess_text(text)
    features = tfidf.transform([cleaned])
    pred_enc = model.predict(features)[0]
    return le.inverse_transform([pred_enc])[0], cleaned

def class_probability(text, tfidf, le, model, target_label=None):
    cleaned = preprocess_text(text)
    features = tfidf.transform([cleaned])

    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(features)[0]
        if target_label:
            class_index = list(le.classes_).index(target_label)
        else:
            class_index = int(np.argmax(probabilities))
        return float(probabilities[class_index]), le.classes_[class_index]

    # Fallback for any future non-probabilistic model:
    # convert decision scores to a normalized softmax distribution.
    scores = np.asarray(model.decision_function(features)).ravel()
    if scores.size == 1:
        probabilities = np.array([1 - 1 / (1 + np.exp(-scores[0])),
                                  1 / (1 + np.exp(-scores[0]))])
    else:
        scores = scores - np.max(scores)
        probabilities = np.exp(scores) / np.exp(scores).sum()
    if target_label:
        class_index = list(le.classes_).index(target_label)
    else:
        class_index = int(np.argmax(probabilities))
    return float(probabilities[class_index]), le.classes_[class_index]

def model_explanation(cleaned, tfidf, model, le, top_n=5):
    features = tfidf.transform([cleaned])
    if features.nnz == 0:
        return []
    feature_names = np.array(tfidf.get_feature_names_out())
    indices = features.nonzero()[1]
    weights = np.asarray(features[:, indices].todense()).ravel()
    pred_enc = model.predict(features)[0]

    if hasattr(model, 'coef_'):
        coef = model.coef_
        class_index = pred_enc if coef.shape[0] > 1 else 0
        contributions = list(zip(feature_names[indices],
                                 coef[class_index, indices] * weights))
    elif hasattr(model, 'feature_log_prob_'):
        contributions = list(zip(feature_names[indices],
                                 model.feature_log_prob_[pred_enc, indices] * weights))
    else:
        contributions = list(zip(feature_names[indices], weights))

    contributions = sorted(contributions, key=lambda item: abs(item[1]), reverse=True)
    return [{'term': term, 'weight': float(weight)}
            for term, weight in contributions[:top_n]]

def analyze_aspects(text, tfidf, le, model):
    overall_sentiment, cleaned = predict_sentiment(text, tfidf, le, model)
    units = split_opinion_units(text)
    aspect_rows = {}

    for unit in units:
        aspects = find_aspects_in_unit(unit) or ['Overall Experience']
        score, evidence = score_opinion_unit(unit)
        fallback, _ = predict_sentiment(unit, tfidf, le, model)
        sentiment = label_from_score(score, fallback)

        for aspect in aspects:
            current = aspect_rows.setdefault(aspect, {
                'Aspect': aspect,
                'Sentiment': sentiment,
                'Score': 0,
                'Evidence': [],
                'Context': []
            })
            current['Score'] += score
            current['Evidence'].extend(evidence)
            current['Context'].append(unit)
            current['Sentiment'] = label_from_score(current['Score'], sentiment)

    rows = []
    for row in aspect_rows.values():
        evidence_terms = []
        seen = set()
        for item in row['Evidence']:
            key = (item['term'], item['polarity'])
            if key not in seen:
                evidence_terms.append(f"{item['term']} ({item['polarity']})")
                seen.add(key)
        aspect_context = ' '.join(row['Context'])
        confidence, model_label = class_probability(aspect_context, tfidf, le, model)
        rule_label = row['Sentiment']
        rows.append({
            'Aspect': row['Aspect'],
            'Sentiment': model_label,
            'Confidence': f"{confidence * 100:.0f}%",
            'Lexicon Label': rule_label,
            'Evidence': ', '.join(evidence_terms) if evidence_terms
                        else 'ML fallback from aspect context',
            'Context': ' | '.join(row['Context'][:2])
        })

    if rows:
        counts = pd.Series([r['Sentiment'] for r in rows]).value_counts()
        aspect_overall = counts.index[0]
    else:
        aspect_overall = overall_sentiment

    return {
        'overall_sentiment': aspect_overall,
        'model_sentiment': overall_sentiment,
        'cleaned': cleaned,
        'languages': detect_supported_languages(text),
        'aspects': rows,
        'model_explanation': model_explanation(cleaned, tfidf, model, le)
    }

# ── SIDEBAR ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:10px 0 20px;'>
        <div style='font-size:2.5rem;'>🧠</div>
        <div style='color:#e8c86d; font-weight:700; font-size:1.1rem;'>
            NLP Sentiment Analyzer
        </div>
        <div style='color:#8892b0; font-size:0.75rem; margin-top:4px;'>
            21CSE356T · SRMIST
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio("📌 Navigation", [
        "🏠 Home & Predict",
        "📊 Model Performance",
        "🔍 Data Explorer",
        "🔬 NLP Pipeline Demo",
        "📁 Upload Dataset"
    ])

    st.markdown("---")
    st.markdown("""
    <div style='color:#8892b0; font-size:0.78rem; line-height:1.8;'>
    <b style='color:#e8c86d;'>NLP Topics Covered</b><br>
    ✅ Tokenization (Unit 1)<br>
    ✅ Stopword Removal (Unit 1)<br>
    ✅ POS Tagging (Unit 2)<br>
    ✅ Lemmatization (Unit 2)<br>
    ✅ TF-IDF Vectorization (Unit 3)<br>
    ✅ Text Classification (Unit 3)<br>
    ✅ Naive Bayes · LR · SVM
    </div>
    """, unsafe_allow_html=True)

# ── LOAD DATA & TRAIN ─────────────────────────────────────────
if 'custom_df' not in st.session_state:
    st.session_state['custom_df'] = None

df_use = (st.session_state['custom_df']
          if st.session_state['custom_df'] is not None
          else pd.DataFrame(SAMPLE_DATA))

data_hash = str(len(df_use)) + str(df_use['rating'].sum())

with st.spinner("🔄 Training models... please wait"):
    tfidf, le, results, y_test, df_processed = train_models(data_hash, df_use)

best_name  = max(results, key=lambda x: results[x]['accuracy'])
best_model = results[best_name]['model']

# ════════════════════════════════════════════════════════════
#  PAGE 1 : HOME & PREDICT
# ════════════════════════════════════════════════════════════
if page == "🏠 Home & Predict":

    st.markdown("""
    <h1 style='color:#e8e6f0; margin-bottom:4px;'>
        🧠 Sentiment Analysis of E-Commerce Reviews
    </h1>
    <p style='color:#8892b0; font-size:0.95rem; margin-bottom:24px;'>
        Natural Language Processing · 21CSE356T · SRMIST · Units 1, 2, 3
    </p>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <h2>{results['SVM']['accuracy']*100:.1f}%</h2>
            <p>SVM Accuracy</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card'>
            <h2>{results['Logistic Regression']['accuracy']*100:.1f}%</h2>
            <p>Logistic Regression</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='metric-card'>
            <h2>{results['Naive Bayes']['accuracy']*100:.1f}%</h2>
            <p>Naive Bayes</p></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class='metric-card'>
            <h2>{len(df_processed)}</h2>
            <p>Total Reviews</p></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""<div class='section-header'>
        <h3>🔮 Live Sentiment Predictor</h3></div>""", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        model_choice = st.selectbox("Choose Model", list(results.keys()),
                                    index=list(results.keys()).index(best_name))
        user_input = st.text_area(
            "Enter a product review:",
            placeholder="Type any e-commerce review here...",
            height=130
        )
        examples = [
            "The battery is amazing but the camera quality is terrible.",
            "Product acha hai but delivery bahut late thi.",
            "Price is worth it, packaging was damaged, and support was helpful.",
        ]
        st.markdown("<p style='color:#8892b0; font-size:0.8rem;'>💡 Quick examples:</p>",
                    unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (col, ex) in enumerate(zip(cols, examples)):
            with col:
                if st.button(f"Example {i+1}", use_container_width=True):
                    st.session_state['example_text'] = ex
                    st.rerun()

        if 'example_text' in st.session_state and not user_input:
            user_input = st.session_state['example_text']

        predict_btn = st.button("🔍 Analyze Sentiment", type="primary",
                                use_container_width=True)

    with col_right:
        if predict_btn and user_input.strip():
            chosen_model = results[model_choice]['model']
            analysis = analyze_aspects(user_input, tfidf, le, chosen_model)
            sentiment = analysis['overall_sentiment']
            cleaned = analysis['cleaned']
            css_class = {'Positive':'result-positive',
                         'Negative':'result-negative',
                         'Neutral':'result-neutral'}.get(sentiment,'result-neutral')
            emoji = {'Positive':'😊','Negative':'😠','Neutral':'😐'}.get(sentiment,'❓')
            color = {'Positive':'#4caf50','Negative':'#f44336',
                     'Neutral':'#ff9800'}.get(sentiment)
            st.markdown(f"""
            <div class='{css_class}'>
                <h2>{emoji}</h2>
                <h2 style='color:{color}; margin:8px 0 4px;'>{sentiment}</h2>
                <p style='color:#8892b0; font-size:0.85rem;'>
                    Aspect-based result | ML baseline: {analysis['model_sentiment']} | {model_choice}
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Detected Language Family:** " + ", ".join(analysis['languages']))
            st.markdown("**Aspect Sentiment Breakdown:**")
            st.dataframe(pd.DataFrame(analysis['aspects']), use_container_width=True)
            st.markdown("**Explainability: model terms behind the baseline prediction**")
            if analysis['model_explanation']:
                explain_html = ' '.join(
                    f"<span class='tag tag-orange'>{html.escape(item['term'])}: {item['weight']:.3f}</span>"
                    for item in analysis['model_explanation']
                )
                st.markdown(explain_html, unsafe_allow_html=True)
            else:
                st.info("No TF-IDF explanation terms were active for this input.")
            st.markdown("**Preprocessed Tokens:**")
            tokens    = cleaned.split()
            token_html = ' '.join(
                f"<span class='tag tag-blue'>{html.escape(t)}</span>" for t in tokens[:20])
            st.markdown(f"<div style='margin-top:8px;'>{token_html}</div>",
                        unsafe_allow_html=True)
        elif predict_btn:
            st.warning("⚠️ Please enter a review first.")
        else:
            st.markdown("""
            <div style='background:#1a1f2e; border:1px dashed #2d3748;
                        border-radius:12px; padding:40px; text-align:center;'>
                <div style='font-size:2.5rem;'>💬</div>
                <p style='color:#8892b0; margin-top:10px;'>
                    Enter a review and click<br>
                    <b style='color:#e8c86d;'>Analyze Sentiment</b>
                </p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""<div class='section-header'>
        <h3>📋 Batch Prediction</h3></div>""", unsafe_allow_html=True)

    batch_input = st.text_area(
        "Enter multiple reviews (one per line):",
        height=100,
        placeholder="Great product but delivery was late.\nProduct acha hai but price mehenga.\nBattery is good, camera is bad."
    )
    if st.button("▶️ Run Batch Analysis", use_container_width=True):
        lines = [l.strip() for l in batch_input.split('\n') if l.strip()]
        if lines:
            batch_results = []
            for line in lines:
                analysis = analyze_aspects(line, tfidf, le, best_model)
                sent = analysis['overall_sentiment']
                emoji = {'Positive':'😊','Negative':'😠','Neutral':'😐'}.get(sent,'❓')
                aspect_summary = '; '.join(
                    f"{row['Aspect']}: {row['Sentiment']}" for row in analysis['aspects']
                )
                batch_results.append({
                    'Review': line,
                    'Detected Language': ', '.join(analysis['languages']),
                    'Overall Sentiment': f"{emoji} {sent}",
                    'Aspect Sentiments': aspect_summary
                })
            batch_df = pd.DataFrame(batch_results)
            st.dataframe(batch_df, use_container_width=True)
            st.download_button(
                "Download aspect analysis CSV",
                data=batch_df.to_csv(index=False).encode('utf-8'),
                file_name='aspect_multilingual_sentiment_results.csv',
                mime='text/csv',
                use_container_width=True
            )
        else:
            st.warning("Please enter at least one review.")

# ════════════════════════════════════════════════════════════
#  PAGE 2 : MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════
elif page == "📊 Model Performance":
    st.markdown("<h2 style='color:#e8e6f0;'>📊 Model Performance Dashboard</h2>",
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    names  = list(results.keys())
    colors = ['#FF9800','#2196F3','#4CAF50']

    with col1:
        accs = [results[n]['accuracy']*100 for n in names]
        fig  = go.Figure(go.Bar(x=names, y=accs, marker_color=colors,
                                text=[f'{a:.1f}%' for a in accs],
                                textposition='outside'))
        fig.update_layout(title='Accuracy Comparison', yaxis_range=[0,115],
                          plot_bgcolor='#1a1f2e', paper_bgcolor='#1a1f2e',
                          font_color='#e8e6f0', yaxis_title='Accuracy (%)')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        f1s = [results[n]['f1']*100 for n in names]
        fig2 = go.Figure(go.Bar(x=names, y=f1s, marker_color=colors,
                                text=[f'{f:.1f}%' for f in f1s],
                                textposition='outside'))
        fig2.update_layout(title='F1-Score Comparison', yaxis_range=[0,115],
                           plot_bgcolor='#1a1f2e', paper_bgcolor='#1a1f2e',
                           font_color='#e8e6f0', yaxis_title='F1-Score (%)')
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""<div class='section-header'>
        <h3>🔲 Confusion Matrix</h3></div>""", unsafe_allow_html=True)

    sel = st.selectbox("Select model:", list(results.keys()))
    cm  = confusion_matrix(y_test, results[sel]['y_pred'])
    fig3, ax = plt.subplots(figsize=(5, 3.5))
    fig3.patch.set_facecolor('#1a1f2e')
    ax.set_facecolor('#1a1f2e')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_,
                ax=ax, linewidths=0.5, annot_kws={'color':'white'})
    ax.set_title(f'Confusion Matrix — {sel}', color='white', pad=12)
    ax.set_xlabel('Predicted', color='#8892b0')
    ax.set_ylabel('Actual', color='#8892b0')
    ax.tick_params(colors='#8892b0')
    col_m, _ = st.columns([1,1])
    with col_m:
        st.pyplot(fig3)

    st.markdown("""<div class='section-header'>
        <h3>📋 Classification Report</h3></div>""", unsafe_allow_html=True)
    report_rows = []
    for cls in le.classes_:
        r = results[sel]['report'].get(cls, {})
        if r:
            report_rows.append({
                'Class':     cls,
                'Precision': f"{r['precision']*100:.1f}%",
                'Recall':    f"{r['recall']*100:.1f}%",
                'F1-Score':  f"{r['f1-score']*100:.1f}%",
                'Support':   int(r['support'])
            })
    st.dataframe(pd.DataFrame(report_rows), use_container_width=True)

# ════════════════════════════════════════════════════════════
#  PAGE 3 : DATA EXPLORER
# ════════════════════════════════════════════════════════════
elif page == "🔍 Data Explorer":
    st.markdown("<h2 style='color:#e8e6f0;'>🔍 Data Explorer</h2>",
                unsafe_allow_html=True)

    colors_map = {'Positive':'#4CAF50','Negative':'#F44336','Neutral':'#FF9800'}
    dist = df_processed['sentiment'].value_counts()

    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(values=dist.values, names=dist.index,
                     color=dist.index, color_discrete_map=colors_map,
                     title='Sentiment Distribution')
        fig.update_layout(plot_bgcolor='#1a1f2e', paper_bgcolor='#1a1f2e',
                          font_color='#e8e6f0')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.histogram(df_processed, x='rating', color='sentiment',
                            color_discrete_map=colors_map,
                            title='Rating Distribution by Sentiment', nbins=5)
        fig2.update_layout(plot_bgcolor='#1a1f2e', paper_bgcolor='#1a1f2e',
                           font_color='#e8e6f0')
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""<div class='section-header'>
        <h3>Aspect Coverage in Dataset</h3></div>""", unsafe_allow_html=True)
    aspect_counts = {aspect: 0 for aspect in ASPECT_KEYWORDS}
    aspect_counts['Overall Experience'] = 0
    for review in df_processed['review'].head(500):
        matched = set()
        for unit in split_opinion_units(review):
            matched.update(find_aspects_in_unit(unit) or ['Overall Experience'])
        for aspect in matched:
            aspect_counts[aspect] = aspect_counts.get(aspect, 0) + 1
    aspect_df = pd.DataFrame({
        'Aspect': list(aspect_counts.keys()),
        'Review Count': list(aspect_counts.values())
    }).sort_values('Review Count', ascending=False)
    fig_aspects = px.bar(aspect_df, x='Aspect', y='Review Count',
                         title='Detected Aspect Mentions')
    fig_aspects.update_layout(plot_bgcolor='#1a1f2e', paper_bgcolor='#1a1f2e',
                              font_color='#e8e6f0')
    st.plotly_chart(fig_aspects, use_container_width=True)

    st.markdown("""<div class='section-header'>
        <h3>☁️ Word Clouds by Sentiment</h3></div>""", unsafe_allow_html=True)

    wc_col1, wc_col2, wc_col3 = st.columns(3)
    for (cls, cmap, col) in [('Positive','Greens',wc_col1),
                              ('Negative','Reds',wc_col2),
                              ('Neutral','Oranges',wc_col3)]:
        text = ' '.join(df_processed[df_processed['sentiment']==cls]['cleaned_review'])
        with col:
            st.markdown(f"**{cls} Reviews**")
            if text.strip():
                wc = WordCloud(width=350, height=220,
                               background_color='#1a1f2e',
                               colormap=cmap, max_words=60).generate(text)
                fig_wc, ax_wc = plt.subplots(figsize=(4, 2.5))
                fig_wc.patch.set_facecolor('#1a1f2e')
                ax_wc.imshow(wc, interpolation='bilinear')
                ax_wc.axis('off')
                st.pyplot(fig_wc)
            else:
                st.info("Not enough data.")

    st.markdown("""<div class='section-header'>
        <h3>📄 Dataset Preview</h3></div>""", unsafe_allow_html=True)
    filter_sent = st.multiselect("Filter by Sentiment",
                                  ['Positive','Negative','Neutral'],
                                  default=['Positive','Negative','Neutral'])
    filtered = df_processed[df_processed['sentiment'].isin(filter_sent)]
    st.dataframe(filtered[['review','rating','sentiment']].head(30),
                 use_container_width=True)

# ════════════════════════════════════════════════════════════
#  PAGE 4 : NLP PIPELINE DEMO
# ════════════════════════════════════════════════════════════
elif page == "🔬 NLP Pipeline Demo":
    st.markdown("<h2 style='color:#e8e6f0;'>🔬 NLP Pipeline — Step by Step</h2>",
                unsafe_allow_html=True)

    demo_input = st.text_input(
        "Enter a review to trace:",
        value="This product is NOT bad at all!! Great quality totally worth it."
    )

    if demo_input:
        lemmatizer, stop_words_set = get_nlp_tools()

        # Step 1
        st.markdown("""<div class='section-header'>
            <h3>Step 1 · Original Text</h3></div>""", unsafe_allow_html=True)
        st.markdown(f"<div class='token-box'>{demo_input}</div>",
                    unsafe_allow_html=True)

        # Step 2
        step2 = demo_input.lower()
        st.markdown("""<div class='section-header'>
            <h3>Step 2 · Lowercase</h3></div>""", unsafe_allow_html=True)
        st.markdown(f"<div class='token-box'>{step2}</div>", unsafe_allow_html=True)

        # Step 3
        step3 = re.sub(r'[^a-zA-Z\s]', '', step2)
        st.markdown("""<div class='section-header'>
            <h3>Step 3 · Remove Special Characters</h3></div>""",
            unsafe_allow_html=True)
        st.markdown(f"<div class='token-box'>{step3}</div>", unsafe_allow_html=True)

        # Step 4
        try:
            tokens = word_tokenize(step3)
        except Exception:
            tokens = step3.split()
        st.markdown("""<div class='section-header'>
            <h3>Step 4 · Tokenization (Unit 1)</h3></div>""",
            unsafe_allow_html=True)
        token_html = ' '.join(
            f"<span class='tag tag-blue'>{t}</span>" for t in tokens)
        st.markdown(token_html, unsafe_allow_html=True)

        # Step 5
        kept    = [t for t in tokens if t not in stop_words_set and len(t) > 2]
        removed = [t for t in tokens if t not in kept]
        st.markdown("""<div class='section-header'>
            <h3>Step 5 · Stopword Removal (keeping negations)</h3></div>""",
            unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**✅ Kept:**")
            st.markdown(' '.join(
                f"<span class='tag tag-green'>{t}</span>" for t in kept),
                unsafe_allow_html=True)
        with c2:
            st.markdown("**❌ Removed:**")
            st.markdown(' '.join(
                f"<span class='tag tag-red'>{t}</span>" for t in removed)
                or "<i style='color:#8892b0'>none</i>",
                unsafe_allow_html=True)

        # Step 6
        try:
            pos_tagged = pos_tag(kept)
        except Exception:
            pos_tagged = [(t, 'NN') for t in kept]
        st.markdown("""<div class='section-header'>
            <h3>Step 6 · POS Tagging (Unit 2)</h3></div>""",
            unsafe_allow_html=True)
        pos_html = ' '.join(
            f"<span class='tag tag-orange'>{w} <sub>{t}</sub></span>"
            for w, t in pos_tagged)
        st.markdown(pos_html, unsafe_allow_html=True)
        st.markdown("""<p style='color:#8892b0; font-size:0.78rem; margin-top:6px;'>
            NN=Noun · VB=Verb · JJ=Adjective · RB=Adverb</p>""",
            unsafe_allow_html=True)

        # Step 7
        lemmatized = [lemmatizer.lemmatize(w, get_wordnet_pos(t))
                      for w, t in pos_tagged]
        st.markdown("""<div class='section-header'>
            <h3>Step 7 · Lemmatization (Unit 2)</h3></div>""",
            unsafe_allow_html=True)
        changes = [(o, l) for (o, _), l in zip(pos_tagged, lemmatized) if o != l]
        if changes:
            for orig, lemma in changes:
                st.markdown(
                    f"<span class='tag tag-orange'>{orig}</span> → "
                    f"<span class='tag tag-green'>{lemma}</span>",
                    unsafe_allow_html=True)
        else:
            st.markdown("<i style='color:#8892b0'>No changes (words already in root form)</i>",
                        unsafe_allow_html=True)
        final = ' '.join(lemmatized)
        st.markdown(f"<br><b>Final cleaned text:</b><br>"
                    f"<div class='token-box'>{final}</div>",
                    unsafe_allow_html=True)

        # Step 8
        st.markdown("""<div class='section-header'>
            <h3>Step 8 · TF-IDF + Prediction (Unit 3)</h3></div>""",
            unsafe_allow_html=True)
        features = tfidf.transform([final])
        pred_enc = best_model.predict(features)[0]
        pred_lbl = le.inverse_transform([pred_enc])[0]
        emoji    = {'Positive':'😊','Negative':'😠','Neutral':'😐'}.get(pred_lbl,'❓')
        color    = {'Positive':'#4caf50','Negative':'#f44336',
                    'Neutral':'#ff9800'}.get(pred_lbl)

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Non-zero TF-IDF features", features.nnz)
            st.metric("Vocabulary size", tfidf.max_features)
        with c2:
            st.markdown(f"""
            <div style='background:#1a1f2e; border:2px solid {color};
                        border-radius:10px; padding:20px; text-align:center;'>
                <div style='font-size:2rem;'>{emoji}</div>
                <div style='color:{color}; font-size:1.5rem;
                            font-weight:700;'>{pred_lbl}</div>
                <div style='color:#8892b0; font-size:0.8rem;'>Final Prediction</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""<div class='section-header'>
            <h3>Step 9 · Aspect Extraction + Explainability</h3></div>""",
            unsafe_allow_html=True)
        aspect_analysis = analyze_aspects(demo_input, tfidf, le, best_model)
        st.write("Detected language family:", ", ".join(aspect_analysis['languages']))
        st.dataframe(pd.DataFrame(aspect_analysis['aspects']), use_container_width=True)
        if aspect_analysis['model_explanation']:
            terms = ' '.join(
                f"<span class='tag tag-orange'>{html.escape(item['term'])}: {item['weight']:.3f}</span>"
                for item in aspect_analysis['model_explanation']
            )
            st.markdown(terms, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
#  PAGE 5 : UPLOAD DATASET
# ════════════════════════════════════════════════════════════
elif page == "📁 Upload Dataset":
    st.markdown("<h2 style='color:#e8e6f0;'>📁 Upload Your Own Dataset</h2>",
                unsafe_allow_html=True)
    st.markdown("""
    <p style='color:#8892b0;'>
    Upload a CSV with columns: <b style='color:#e8c86d;'>rating</b> (1–5) and
    <b style='color:#e8c86d;'>review</b> (text).<br>
    Compatible with
    <a href='https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews'
       style='color:#4fc3f7;'>Amazon Fine Food Reviews</a>
    (Score + Text columns).
    </p>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload CSV file", type=['csv'])
    if uploaded:
        try:
            raw = pd.read_csv(uploaded)
            st.write("**Preview:**")
            st.dataframe(raw.head(), use_container_width=True)
            st.write(f"Columns: `{list(raw.columns)}`")

            col_map = {}
            for c in raw.columns:
                if c.lower() in ['score','rating','stars']:
                    col_map['rating'] = c
                if c.lower() in ['text','review','reviewtext']:
                    col_map['review'] = c

            rating_col = st.selectbox("Select RATING column", raw.columns.tolist(),
                index=raw.columns.tolist().index(col_map.get('rating', raw.columns[0])))
            review_col = st.selectbox("Select REVIEW column", raw.columns.tolist(),
                index=raw.columns.tolist().index(col_map.get('review', raw.columns[1])))
            max_rows   = st.slider("Rows to use", 100, min(5000, len(raw)), 500)

            if st.button("✅ Use This Dataset", type="primary"):
                df_new = raw[[rating_col, review_col]].dropna().head(max_rows)
                df_new.columns = ['rating', 'review']
                df_new['rating'] = pd.to_numeric(df_new['rating'], errors='coerce')
                df_new = df_new.dropna()
                st.session_state['custom_df'] = df_new
                st.success(f"✅ Loaded {len(df_new)} reviews! Go to other pages.")
                st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.info("Using built-in sample dataset (40 reviews).")
        if st.button("🔄 Reset to Sample Dataset"):
            st.session_state['custom_df'] = None
            st.rerun()

    st.markdown("""
    <div style='background:#1a1f2e; border:1px solid #2d3748;
                border-radius:10px; padding:20px; margin-top:20px;'>
        <b style='color:#e8c86d;'>📥 Free Datasets:</b><br><br>
        <span style='color:#8892b0;'>
        1. <a href='https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews'
              style='color:#4fc3f7;'>Amazon Fine Food Reviews (Kaggle)</a>
           — 568K reviews<br><br>
        2. <a href='https://www.kaggle.com/datasets/bittlingmayer/amazonreviews'
              style='color:#4fc3f7;'>Amazon Reviews Sentiment (Kaggle)</a>
           — 3.6M reviews
        </span>
    </div>
    """, unsafe_allow_html=True)
