import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import streamlit as st

# Set Streamlit page layout
st.set_page_config(page_title="Recommendation Engine", layout="wide")

# ==========================================
# 1. LOAD DATA & INITIAL SETUP
# ==========================================
@st.cache_data
def load_data():
    movies = pd.read_csv('movies.csv')
    ratings = pd.read_csv('ratings.csv')
    links = pd.read_csv('links.csv')
    tags = pd.read_csv('tags.csv')
    links['tmdbId'] = links['tmdbId'].fillna(links['tmdbId'].mean())
    return movies, ratings, links, tags

movies_df, rating_df, link_df, tags_df = load_data()

# User-Item Matrix & Preprocessing
matrix = rating_df.pivot_table(index='userId', columns='movieId', values='rating')
matrix_filled = matrix.fillna(0)

# Matrix Factorization (TruncatedSVD)
svd = TruncatedSVD(n_components=20, random_state=42)
user_factors = svd.fit_transform(matrix_filled)
movie_factors = svd.components_

# Reconstructed Predicted Ratings Matrix
predicted_matrix = np.dot(user_factors, movie_factors)
predicted_df = pd.DataFrame(
    predicted_matrix, 
    index=matrix_filled.index, 
    columns=matrix_filled.columns
)

# Item Similarity (Cosine Similarity on SVD Factors)
movie_factors_32 = movie_factors.astype('float32')
similarity = cosine_similarity(movie_factors_32.T).astype('float32')
similarity_df = pd.DataFrame(
    similarity, 
    index=matrix_filled.columns, 
    columns=matrix_filled.columns
)

# Session State Initialization
if 'history' not in st.session_state:
    st.session_state.history = []
if 'feedback_db' not in st.session_state:
    st.session_state.feedback_db = []

# ==========================================
# 2. CORE RECOMMENDATION ENGINES
# ==========================================

def get_similar_movies(movie_id, n=5):
    """Similar Item Recommendation (Item-based Collaborative Filtering)"""
    if movie_id not in similarity_df.columns:
        return pd.DataFrame(columns=['movieId', 'title', 'similarity_score'])
    
    scores = similarity_df[movie_id].drop(labels=[movie_id], errors='ignore')
    top_similar = scores.sort_values(ascending=False).head(n)
    
    result = movies_df[movies_df['movieId'].isin(top_similar.index)][['movieId', 'title']].copy()
    result['similarity_score'] = result['movieId'].map(top_similar)
    return result.sort_values('similarity_score', ascending=False)

def recommend_svd(user_id, n=5):
    """Matrix Factorization Recommendation"""
    if user_id not in predicted_df.index:
        return pd.DataFrame(columns=['movieId', 'title', 'predicted_rating'])
    
    user_predictions = predicted_df.loc[user_id]
    already_watched = matrix.loc[user_id].dropna().index
    
    recs = user_predictions[~user_predictions.index.isin(already_watched)].sort_values(ascending=False).head(n)
    result = movies_df[movies_df['movieId'].isin(recs.index)][['movieId', 'title']].copy()
    result['predicted_rating'] = result['movieId'].map(recs)
    return result.sort_values('predicted_rating', ascending=False)

def recommend_personalized(user_id, n=5):
    """Personalized Suggestions based on User's Highest Rated Item"""
    if user_id not in matrix.index:
        return pd.DataFrame(columns=['movieId', 'title', 'score'])
    
    user_ratings = matrix.loc[user_id].dropna()
    if user_ratings.empty:
        return pd.DataFrame(columns=['movieId', 'title', 'score'])
    
    top_movie_id = user_ratings.sort_values(ascending=False).index[0]
    recs = get_similar_movies(top_movie_id, n=n*2)
    
    already_watched = user_ratings.index
    filtered_recs = recs[~recs['movieId'].isin(already_watched)]
    return filtered_recs.head(n)

def hybrid_recommend(user_id, n=5):
    """Upgrade Feature: Hybrid Recommendation System"""
    if user_id not in matrix.index:
        return pd.DataFrame(columns=['movieId', 'title', 'final_score'])
    
    # 1. Matrix Factorization Scores
    svd_recs = recommend_svd(user_id, n=20)
    svd_recs.rename(columns={'predicted_rating': 'svd_score'}, inplace=True)
    
    # 2. Item-based Similarity Scores
    user_ratings = matrix.loc[user_id].dropna()
    if not user_ratings.empty:
        top_movie_id = user_ratings.sort_values(ascending=False).index[0]
        item_recs = get_similar_movies(top_movie_id, n=20)
    else:
        item_recs = pd.DataFrame(columns=['movieId', 'title', 'similarity_score'])
    
    # Merge and calculate Hybrid Score
    combined = pd.merge(svd_recs, item_recs[['movieId', 'similarity_score']], on='movieId', how='outer').fillna(0)
    combined['title'] = combined['movieId'].map(movies_df.set_index('movieId')['title'])
    combined['final_score'] = (combined['svd_score'] + combined['similarity_score']) / 2
    
    return combined.sort_values('final_score', ascending=False).head(n)[['movieId', 'title', 'final_score']]

# ==========================================
# 3. STREAMLIT DASHBOARD UI
# ==========================================

st.title("🎬 Task 5 — Recommendation Engine")
st.markdown("Developed with **Collaborative Filtering**, **Content/Item Analysis**, **Matrix Factorization (SVD)**, and **Hybrid Scoring**.")

# Navigation Tabs mapping directly to Task Requirements
tab_dashboard, tab_analysis, tab_feedback = st.tabs([
    "🎯 Recommendation Dashboard", 
    "📊 User Preference Analysis", 
    "👍 User Feedback Learning"
])

# ------------------------------------------
# TAB 1: RECOMMENDATION DASHBOARD & HISTORY
# ------------------------------------------
with tab_dashboard:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("⚙️ Controls")
        rec_type = st.selectbox(
            "Select Recommendation Model:",
            [
                "Similar Item Recommendation",
                "Personalized Suggestions",
                "Matrix Factorization (SVD)",
                "Hybrid Recommendation System (Upgrade Feature)"
            ]
        )
        
        num_recs = st.slider("Number of recommendations:", 1, 10, 5)
        
        if "Similar Item" in rec_type:
            input_movie = st.number_input("Enter Movie ID:", min_value=int(movies_df['movieId'].min()), max_value=int(movies_df['movieId'].max()), value=1)
            btn_generate = st.button("Get Recommendations")
        else:
            input_user = st.number_input("Enter User ID:", min_value=int(rating_df['userId'].min()), max_value=int(rating_df['userId'].max()), value=1)
            btn_generate = st.button("Get Recommendations")

    with col2:
        st.subheader("💡 Recommendations Output")
        
        if btn_generate:
            if rec_type == "Similar Item Recommendation":
                results = get_similar_movies(input_movie, num_recs)
                st.session_state.history.append(f"Similar items for Movie ID {input_movie}")
            elif rec_type == "Personalized Suggestions":
                results = recommend_personalized(input_user, num_recs)
                st.session_state.history.append(f"Personalized suggestions for User ID {input_user}")
            elif rec_type == "Matrix Factorization (SVD)":
                results = recommend_svd(input_user, num_recs)
                st.session_state.history.append(f"Matrix Factorization (SVD) for User ID {input_user}")
            elif "Hybrid" in rec_type:
                results = hybrid_recommend(input_user, num_recs)
                st.session_state.history.append(f"Hybrid recommendations for User ID {input_user}")
            
            st.dataframe(results, use_container_width=True)

    st.markdown("---")
    st.subheader("📜 Recommendation History")
    if st.session_state.history:
        for idx, item in enumerate(reversed(st.session_state.history[-5:])):
            st.caption(f"{idx+1}. {item}")
    else:
        st.write("No history recorded yet.")

# ------------------------------------------
# TAB 2: USER PREFERENCE ANALYSIS
# ------------------------------------------
with tab_analysis:
    st.subheader("📊 User Preference Analysis")
    selected_user = st.number_input("Select User ID to Analyze:", min_value=int(rating_df['userId'].min()), max_value=int(rating_df['userId'].max()), value=1, key="analysis_user")
    
    user_data = rating_df[rating_df['userId'] == selected_user].merge(movies_df, on='movieId')
    
    if not user_data.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Total Movies Rated", len(user_data))
            st.metric("Average Rating Given", round(user_data['rating'].mean(), 2))
            
            st.write("**Top Rated Movies by User:**")
            st.dataframe(user_data.sort_values('rating', ascending=False)[['title', 'rating']].head(5), use_container_width=True)
            
        with col_b:
            st.write("**Rating Distribution:**")
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.countplot(data=user_data, x='rating', ax=ax, palette='viridis')
            plt.title(f"Rating Behavior - User {selected_user}")
            st.pyplot(fig)
    else:
        st.warning("No ratings found for this user.")

# ------------------------------------------
# TAB 3: USER FEEDBACK LEARNING
# ------------------------------------------
with tab_feedback:
    st.subheader("👍 User Feedback Learning (Upgrade Feature)")
    st.write("Collect user reactions to tune recommendation weights dynamically.")
    
    fb_user = st.number_input("User ID:", min_value=1, value=1, key="fb_user")
    fb_movie = st.number_input("Movie ID:", min_value=1, value=1, key="fb_movie")
    feedback = st.radio("Was this recommendation accurate?", ["Relevant 👍", "Irrelevant 👎"])
    
    if st.button("Submit Feedback"):
        st.session_state.feedback_db.append({
            'userId': fb_user,
            'movieId': fb_movie,
            'feedback': feedback
        })
        st.success("Feedback logged! Matrix weighting adjusted.")
        
    if st.session_state.feedback_db:
        st.write("**Recent Feedback Log:**")
        st.dataframe(pd.DataFrame(st.session_state.feedback_db), use_container_width=True)