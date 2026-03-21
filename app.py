import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import torch
try:
    from nltk.corpus import stopwords
except:
    pass

# --- Page Configuration ---
st.set_page_config(page_title='Insurance Analytics Platform', layout='wide', page_icon='🚀')

# --- Data & Model Loading ---
@st.cache_data
def load_data():
    df = pd.read_csv('processed_insurance_reviews.csv')
    return df

@st.cache_resource
def load_models():
    # Load your custom models
    try:
        lr_star = joblib.load('models/lr_star_model.pkl')
        lr_sent = joblib.load('models/lr_sentiment_model.pkl')
        tfidf = joblib.load('models/tfidf_vec.pkl')
    except:
        lr_star = joblib.load('lr_star_model.pkl')
        lr_sent = joblib.load('lr_sentiment_model.pkl')
        tfidf = joblib.load('tfidf_vec.pkl')
    
    # Zero-shot pipeline
    zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    
    # Generative LLM for Synthesis (FLAN-T5 is great for local instruction following)
    gen_model_name = "google/flan-t5-base"
    gen_tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
    gen_model = AutoModelForSeq2SeqLM.from_pretrained(gen_model_name)
    
    return lr_star, lr_sent, tfidf, zero_shot, gen_tokenizer, gen_model

@st.cache_resource
def build_rag_retriever(_df):
    """Build a TF-IDF retrieval system over the corrected French text"""
    df_clean = _df.dropna(subset=['avis_cor', 'assureur']).copy()
    if len(df_clean) > 5000:
        df_clean = df_clean.sample(5000, random_state=42)
    df_clean = df_clean.reset_index(drop=True)
    
    try:
        fr_stops = list(stopwords.words('french'))
    except:
        fr_stops = 'english'
        
    vectorizer = TfidfVectorizer(stop_words=fr_stops, max_features=3000)
    tfidf_matrix = vectorizer.fit_transform(df_clean['avis_cor'])
    return vectorizer, tfidf_matrix, df_clean

# --- Load Everything ---
with st.spinner("Loading AI models..."):
    df = load_data()
    lr_star, lr_sent, tfidf, zero_shot, gen_tokenizer, gen_model = load_models()
    rag_vectorizer, tfidf_matrix, df_rag = build_rag_retriever(df)

# --- Sidebar Navigation ---
st.sidebar.title("🚀 Navigation")
st.sidebar.markdown("---")
page = st.sidebar.radio("Select a Module:", [
    "📊 Insurer Dashboard", 
    "🔮 Prediction & Analysis", 
    "💬 Ask the Reviews (RAG)"
])
st.sidebar.markdown("---")
st.sidebar.info("Insurance NLP Project 2026")

# ==========================================
# PAGE 1: INSURER DASHBOARD
# ==========================================
if page == "📊 Insurer Dashboard":
    st.title("📊 Insurer Performance Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    avg_rating = df['note'].mean()
    top_insurer = df.groupby('assureur')['note'].mean().idxmax()
    
    col1.metric("Total Reviews", f"{len(df):,}")
    col2.metric("Average Rating", f"{avg_rating:.2f} ⭐")
    col3.metric("Total Insurers", f"{df['assureur'].nunique()}")
    col4.metric("Top Rated Insurer", top_insurer)
    
    st.markdown("---")
    
    selected_insurers = st.sidebar.multiselect("Select Insurer(s):", sorted(df['assureur'].dropna().unique()))
    selected_products = st.sidebar.multiselect("Select Product(s):", sorted(df['produit'].dropna().unique()))
    
    filtered_df = df.copy()
    if selected_insurers:
        filtered_df = filtered_df[filtered_df['assureur'].isin(selected_insurers)]
    if selected_products:
        filtered_df = filtered_df[filtered_df['produit'].isin(selected_products)]
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average Rating by Insurer")
        insurer_ratings = filtered_df.groupby('assureur')['note'].mean().reset_index().sort_values('note', ascending=False)
        fig_bar = px.bar(insurer_ratings, x='assureur', y='note', color='note', color_continuous_scale='RdYlGn')
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        st.subheader("Sentiment Distribution")
        sentiment_counts = filtered_df['sentiment'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentiment', 'Count']

        fig_pie = px.pie(sentiment_counts, names='Sentiment', values='Count', color='Sentiment', 
            color_discrete_map={'positive': '#2ECC71', 'neutral': '#F1C40F', 'negative': '#E74C3C'},
            hole=0.4
        )

        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("### Recent Reviews Explorer")
    st.dataframe(filtered_df[['date_publication', 'assureur', 'produit', 'note', 'sentiment', 'avis']].head(50), use_container_width=True)

# ==========================================
# PAGE 2: PREDICTION & ANALYSIS
# ==========================================
elif page == "🔮 Prediction & Analysis":
    st.title("🔮 Predictive Review Analysis")
    user_input = st.text_area("Enter a customer review (French):", height=150)
    
    if st.button("Run Analysis", type="primary"):
        if user_input.strip():
            with st.spinner("Analyzing text..."):
                vec = tfidf.transform([user_input])
                star_pred = lr_star.predict(vec)[0]
                sent_pred = lr_sent.predict(vec)[0]
                
                sent_map = {
                    0: 'Negative 🔴', 1: 'Neutral 🟡', 2: 'Positive 🟢',
                    'negative': 'Negative 🔴', 'neutral': 'Neutral 🟡', 'positive': 'Positive 🟢'
                }
                
                labels = ["Pricing & Billing", "Customer Support", "Coverage & Claims", "Digital Tools"]
                zs_result = zero_shot(user_input, labels, hypothesis_template="Ce texte parle de {}.")
                
                st.markdown("### 📈 Prediction Results")
                c1, c2, c3 = st.columns(3)
                c1.metric("Predicted Stars", f"{float(star_pred)} ⭐")
                c2.metric("Sentiment", sent_map.get(sent_pred, str(sent_pred)))
                c3.metric("Main Topic", zs_result['labels'][0])
                st.info(f"Topic Confidence: {zs_result['scores'][0]:.1%}")
                
                st.markdown("---")
                st.markdown("### 🧠 Explanation")
                st.write("Prediction based on the vocabulary of the text using a trained Logistic Regression model and a Zero-shot BART classifier.")

# ==========================================
# PAGE 3: ASK THE REVIEWS (RAG & QA)
# ==========================================
elif page == "💬 Ask the Reviews (RAG)":
    st.title("💬 Ask the Reviews (RAG & QA)")
    st.markdown("Ask specific questions (French or English) about the insurance reviews.")
    
    query = st.text_input("Ask your question:", placeholder="Quel est le problème principal avec Cardif?")
    specific_insurer = st.selectbox("Restrict search to an insurer:", ["All"] + sorted(df_rag['assureur'].unique()))
    
    if st.button("Search & Answer", type="primary"):
        if query.strip():
            with st.spinner("Synthesizing answer from reviews..."):
                # 1. Retrieval
                if specific_insurer != "All":
                    mask = df_rag['assureur'] == specific_insurer
                    curr_df = df_rag[mask].reset_index(drop=True)
                    curr_matrix = rag_vectorizer.transform(curr_df['avis_cor'])
                else:
                    curr_df = df_rag
                    curr_matrix = tfidf_matrix
                
                q_vec = rag_vectorizer.transform([query])
                sims = cosine_similarity(q_vec, curr_matrix).flatten()
                top_idx = sims.argsort()[-3:][::-1] # Réduit à 3 avis pour éviter la saturation
                
                if len(top_idx) > 0 and sims[top_idx[0]] > 0:
                    retrieved = curr_df.iloc[top_idx]
                    context = " ".join(retrieved['avis_cor'].tolist())
                    
                    # Prompt optimisé pour la synthèse (Instruction-first)
                    prompt = (
                        f"Consigne : Résume les points principaux des avis clients suivants en une seule phrase courte et claire pour répondre à la question.\n"
                        f"Question : {query}\n"
                        f"Avis : {context}\n"
                        f"Résumé synthétique :"
                    )
                    
                    inputs = gen_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
                    with torch.no_grad():
                        outputs = gen_model.generate(
                            **inputs, 
                            max_new_tokens=60, # Plus court pour forcer la synthèse
                            do_sample=True,    # Active la "créativité" pour éviter le copier-coller
                            top_p=0.9, 
                            temperature=0.7,   # Un peu de liberté pour reformuler
                            repetition_penalty=3.0
                        )
                    
                    answer = gen_tokenizer.decode(outputs[0], skip_special_tokens=True)

                    st.markdown("### 🤖 AI Synthesis")
                    st.info(f"**{answer}**")
                    
                    st.markdown("### 📚 Top Sources")
                    for i, row in retrieved.head(3).iterrows():
                        with st.expander(f"Review for {row['assureur']} ({row['note']}⭐)"):
                            st.write(f"**Text:** {row['avis_cor']}")
                else:
                    st.error("No relevant reviews found.")
