# Analysis of Insurance Customer Reviews (NLP Project)

This project, developed at **ESILV (Léonard de Vinci Engineering School)**, focuses on analyzing customer satisfaction in the insurance industry using advanced **Natural Language Processing (NLP)** techniques. It includes a full data pipeline, supervised and unsupervised machine learning models, and a deployed **Streamlit** dashboard featuring a **Retrieval-Augmented Generation (RAG)** system.

---

## Authors
* **Thomas Jego** (thomas.jego@edu.devinci.fr)
* **Victoire Dezombre** (victoire.dezombre@edu.devinci.fr)

---

## Key Features

1.  **📊 Insurer Dashboard:** Real-time visualization of satisfaction statistics, average ratings, and sentiment distribution across different insurance companies and products.
2.  **🔮 Predictive Review Analysis:** A tool that predicts the star rating (1-5), sentiment (Positive/Neutral/Negative), and the specific topic (Pricing, Support, etc.) of any raw French review.
3.  **💬 Ask the Reviews (RAG):** A semantic search system that allows users to ask questions about the dataset. It retrieves relevant reviews and uses an LLM (Llama 3.3 via Groq) to synthesize a concise answer.

---

## Tech Stack

* **Language:** Python
* **UI Framework:** Streamlit
* **Data Processing:** Pandas, NumPy, Scikit-learn
* **NLP & Embeddings:** Transformers (HuggingFace), Sentence-Transformers, Word2Vec, GloVe
* **Models:** Logistic Regression (Sentiment & Stars), BART (Zero-shot Topic Classification)
* **LLM Integration:** Groq API (Llama 3.3-70b-versatile)
* **Visualization:** Plotly, WordCloud

---

## Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/Mascode-Dev/insurance-nlp-project.git
cd insurance-nlp-project
```
### 2. Install Dependencies
It is recommended to use a virtual environment.
```base
pip install -r requirements.txt
```

### 3. Set up API Keys
To use the "Ask the Reviews" feature, you will need a Groq API Key.
- Get a free key at Groq Cloud.
- You will enter this key directly into the Streamlit sidebar during runtime.

### 4. Run the Application
```bash
streamlit run app.py
```

March 2026 | DeVinci Higher Education
