import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process
import streamlit as st
import joblib

# Load dataset
df = pd.read_csv("data.csv")

# Features to use
features = [
    "acousticness", "danceability", "energy", "instrumentalness",
    "liveness", "loudness", "speechiness", "tempo", "valence"
]

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(df[features])
similarity = cosine_similarity(X)

# Recommendation function
def recommend_song(song_name, n=5):
    choices = df['song_title'].tolist()
    match = process.extractOne(song_name, choices, score_cutoff=70)
    if not match:
        return None, pd.DataFrame()
    matched_song = match[0]
    idx = df[df['song_title'] == matched_song].index[0]
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    rec_indices = [i[0] for i in sim_scores]
    return matched_song, df.iloc[rec_indices][['song_title','artist']]

# Streamlit UI
st.title("🎵 Song Recommendation System")
st.write("Find songs similar to your favorite track based on audio features!")

song_input = st.text_input("Enter a song title:")
num_recs = st.slider("Number of recommendations", 1, 20, 5)

if st.button("Recommend"):
    matched, recs = recommend_song(song_input, num_recs)
    if matched:
        st.success(f"Matched with: {matched}")
        st.dataframe(recs)
    else:
        st.error("Song not found in dataset. Try another one!")
