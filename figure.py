import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE
from gensim.models import Word2Vec
import shap
import nltk
from nltk.corpus import stopwords

# Ensure NLTK resources are available
nltk.download('stopwords', quiet=True)
STOP_WORDS = list(stopwords.words('french'))

def load_data():
    # Loading the processed review dataset
    df = pd.read_csv('processed_insurance_reviews.csv')
    # Filter for valid reviews and ratings
    df = df.dropna(subset=['avis_cor', 'note', 'assureur'])
    return df

# 1. Distribution of reviews and average ratings (FIXED FOR OVERLAPPING LABELS)
def plot_distribution(df):
    plt.figure(figsize=(14, 8)) # Increased figsize for better label spacing
    
    # Calculate stats grouped by insurance company
    stats = df.groupby('assureur')['note'].agg(['count', 'mean']).sort_values(by='count', ascending=False).head(15)
    
    ax1 = sns.barplot(x=stats.index, y=stats['count'], color='skyblue', label='Number of Reviews')
    
    # Improved xticks handling to prevent overlap
    ax1.set_xticklabels(stats.index, rotation=45, ha='right', fontsize=10)
    
    ax2 = ax1.twinx()
    sns.lineplot(x=stats.index, y=stats['mean'], color='red', marker='o', ax=ax2, label='Avg Rating')
    
    # ax1.set_ylabel('Number of Reviews', fontsize=12)
    ax2.set_ylabel('Average Rating (1-5)', fontsize=12)
    plt.title('Distribution of Reviews and Average Ratings per Insurance Product', fontsize=14, pad=20)
    
    # tight_layout is crucial to ensure labels aren't cut off at the bottom
    plt.tight_layout()
    plt.savefig('distribution_reviews.png', dpi=300)
    plt.show()

# 2. Word cloud of frequent terms
def plot_wordcloud(df):
    text = " ".join(review for review in df.avis_cor.astype(str))
    wordcloud = WordCloud(
        width=800, height=400, 
        background_color='white', 
        stopwords=STOP_WORDS,
        colormap='viridis'
    ).generate(text)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.title("Most Frequent Terms in Cleaned Reviews")
    plt.savefig('wordcloud.png')
    plt.show()

# 3. 2D t-SNE visualization of word embeddings
def plot_tsne(df):
    sentences = [str(text).split() for text in df['avis_cor']]
    w2v_model = Word2Vec(sentences, vector_size=100, window=5, min_count=10, workers=4)
    
    # Selecting top 100 words for clarity
    words = list(w2v_model.wv.index_to_key)[:100]
    word_vectors = np.array([w2v_model.wv[w] for w in words])
    
    tsne = TSNE(n_components=2, perplexity=15, random_state=42, init='pca')
    embeddings_2d = tsne.fit_transform(word_vectors)
    
    plt.figure(figsize=(12, 8))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.5)
    
    for i, word in enumerate(words):
        plt.annotate(word, xy=(embeddings_2d[i, 0], embeddings_2d[i, 1]), fontsize=9)
        
    plt.title("t-SNE Visualization of Word Embeddings")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('tsne_embeddings.png')
    plt.show()

# 4. Confusion Matrix for Sentiment Detection
def plot_confusion_matrix(df):
    df = df.dropna(subset=['sentiment'])
    X = df['avis_cor']
    y = df['sentiment'].map({'negative': 0, 'neutral': 1, 'positive': 2})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    tfidf = TfidfVectorizer(max_features=2000, stop_words=STOP_WORDS)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Neg', 'Neu', 'Pos'], 
                yticklabels=['Neg', 'Neu', 'Pos'])
    plt.title("Confusion Matrix: Sentiment Detection Model")
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('confusion_matrix.png')
    plt.show()

# 5. SHAP Feature Importance (1-star vs 5-star)
def plot_shap_importance(df):
    df_extreme = df[df['note'].isin([1, 5])].copy()
    X = df_extreme['avis_cor']
    y = df_extreme['note'].map({1: 0, 5: 1})
    
    tfidf = TfidfVectorizer(max_features=1000, stop_words=STOP_WORDS)
    X_tfidf = tfidf.fit_transform(X)
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_tfidf, y)
    
    explainer = shap.LinearExplainer(model, X_tfidf, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_tfidf)
    
    plt.figure()
    shap.summary_plot(shap_values, X_tfidf, feature_names=tfidf.get_feature_names_out(), show=False)
    plt.title("SHAP Importance: Impact on 5-Star (Right) vs 1-Star (Left)")
    plt.savefig('shap_importance.png', bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    print("Loading and generating figures...")
    data = load_data()
    
    plot_distribution(data)
    # plot_wordcloud(data)
    # plot_tsne(data)
    # plot_confusion_matrix(data)
    # plot_shap_importance(data)
    
    print("All figures generated and saved in the current directory.")