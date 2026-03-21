import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from groq import Groq
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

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
    
    # Semantic Search Model (Multilingual)
    embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    
    return lr_star, lr_sent, tfidf, zero_shot, embed_model

@st.cache_resource
def build_rag_embeddings(_df, _embed_model):
    """Build a Semantic Search system using Sentence Embeddings"""
    df_clean = _df.dropna(subset=['avis_cor', 'assureur']).copy()
    # Sampling for performance (embeddings take more time than TF-IDF)
    if len(df_clean) > 3000:
        df_clean = df_clean.sample(3000, random_state=42)
    df_clean = df_clean.reset_index(drop=True)
    
    # Pre-compute embeddings for all reviews
    with st.spinner("Calculating semantic embeddings for reviews..."):
        embeddings = _embed_model.encode(df_clean['avis_cor'].tolist(), show_progress_bar=False)
    
    return embeddings, df_clean

# --- Load Everything ---
with st.spinner("Loading AI models..."):
    df = load_data()
    lr_star, lr_sent, tfidf, zero_shot, embed_model = load_models()
    review_embeddings, df_rag = build_rag_embeddings(df, embed_model)

# --- Sidebar Navigation ---
st.sidebar.title("🚀 Navigation")
st.sidebar.markdown("---")
# Groq API Key input in sidebar
groq_api_key = st.sidebar.text_input("Groq API Key", type="password", help="Enter your Groq API Key to enable AI synthesis.")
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
        if not groq_api_key:
            st.error("Please enter your Groq API Key in the sidebar to use this feature.")
        elif query.strip():
            with st.spinner("Synthesizing answer from reviews..."):
                # 1. Semantic Retrieval
                if specific_insurer != "All":
                    mask = df_rag['assureur'] == specific_insurer
                    curr_df = df_rag[mask].reset_index(drop=True)
                    curr_embeddings = review_embeddings[mask.values]
                else:
                    curr_df = df_rag
                    curr_embeddings = review_embeddings
                
                if len(curr_df) == 0:
                    st.warning(f"No reviews found for {specific_insurer}.")
                else:
                    # Encode the query
                    q_vec = embed_model.encode([query])
                    
                    # Compute similarities
                    sims = cosine_similarity(q_vec, curr_embeddings).flatten()
                    top_idx = sims.argsort()[-5:][::-1] # Augmenté à 5 avis pour plus de contexte
                    
                    if len(top_idx) > 0 and sims[top_idx[0]] > 0.25:
                        retrieved = curr_df.iloc[top_idx]
                        context = "\n".join([f"- {row['avis_cor']}" for _, row in retrieved.iterrows()])
                        
                        # Initialize Groq client
                        client = Groq(api_key=groq_api_key)
                        
                        # System prompt pour un comportement pro
                        system_prompt = "Tu es un expert en analyse de satisfaction client dans le secteur de l'assurance. Ton rôle est de synthétiser les avis clients pour répondre de manière précise, honnête et concise."
                        
                        # User prompt optimisé
                        user_prompt = f"""En te basant uniquement sur les avis clients suivants, réponds à la question posée.
                        Si les avis ne contiennent pas la réponse, dis-le poliment.

                        Question : {query}

                        Avis clients :
                        {context}

                        Réponse synthétique (en français) :"""
                        
                        try:
                            completion = client.chat.completions.create(
                                model="llama-3.3-70b-versatile",
                                messages=[
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": user_prompt}
                                ],
                                temperature=0.5,
                                max_tokens=200
                            )
                            
                            answer = completion.choices[0].message.content

                            st.markdown("### 🤖 AI Synthesis")
                            st.success(answer)
                            
                            st.markdown("### 📚 Top Sources")
                            for i, row in retrieved.head(3).iterrows():
                                with st.expander(f"Review for {row['assureur']} ({row['note']}⭐)"):
                                    st.write(f"**Text:** {row['avis_cor']}")
                        except Exception as e:
                            st.error(f"Error with Groq API: {e}")
                    else:
                        st.error("No relevant reviews found for your question.")
