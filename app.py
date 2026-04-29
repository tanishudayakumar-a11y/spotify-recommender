"""
Streamlit UI for the mini Spotify recommender.

Run locally:
    streamlit run app.py

Deploy:
    Push to GitHub, then deploy at https://share.streamlit.io
"""

import streamlit as st
import pandas as pd

from recommender import SpotifyRecommender


# ---------- page setup ----------

st.set_page_config(
    page_title="Mini Spotify Recommender",
    page_icon="🎵",
    layout="wide",
)

st.title("🎵 Mini Spotify Recommender")
st.caption(
    "Pick a song you like — get songs that *feel* similar based on Spotify's audio "
    "features (energy, danceability, valence, tempo, etc.). Built with scikit-learn's "
    "nearest-neighbor search over ~90k tracks."
)


# ---------- load data once and cache ----------

@st.cache_resource
def load_recommender():
    rec = SpotifyRecommender("data/spotify_tracks.csv")
    rec.fit()
    return rec


with st.spinner("Loading 90k tracks and building index..."):
    rec = load_recommender()


# ---------- sidebar controls ----------

with st.sidebar:
    st.header("Controls")

    seed_song = st.text_input(
        "Song name",
        value="Heat Waves",
        help="Partial matches are OK ('blinding' will find 'Blinding Lights').",
    )
    seed_artist = st.text_input(
        "Artist (optional)",
        value="Glass Animals",
        help="Helps disambiguate songs with common names.",
    )
    k = st.slider("Number of recommendations", min_value=5, max_value=25, value=10)
    same_genre = st.checkbox(
        "Same-genre only",
        value=False,
        help="Restrict recs to the same genre as the seed. Cleaner results for pop songs.",
    )

    st.divider()
    st.caption("Built as a sophomore project — see [GitHub](https://github.com/) for source.")


# ---------- main area ----------

if not seed_song:
    st.info("Enter a song name in the sidebar to get started.")
    st.stop()

try:
    with st.spinner(f"Finding songs similar to '{seed_song}'..."):
        recs = rec.recommend_by_name(
            seed_song,
            artist=seed_artist or None,
            k=k,
            same_genre_only=same_genre,
        )
except Exception as e:
    st.error(f"Couldn't get recommendations: {e}")
    st.stop()

if recs.empty:
    st.warning(
        "No recommendations matched. Try unchecking 'Same-genre only' or a different seed song."
    )
    st.stop()

# Format for display
display = recs.copy()
display["similarity"] = (display["similarity"] * 100).round(1).astype(str) + "%"
display.columns = ["Track", "Artist(s)", "Genre", "Similarity"]
display.index = display.index + 1  # 1-indexed

st.subheader("Recommendations")
st.dataframe(display, use_container_width=True, height=min(60 + 35 * len(display), 700))


# ---------- "how it works" footer ----------

with st.expander("How does this work?"):
    st.markdown(
        """
        Each track in the dataset has a 9-dimensional vector of audio features:
        **danceability, energy, valence, acousticness, instrumentalness, liveness,
        speechiness, tempo, loudness**.

        1. We standardize all features (so tempo in BPM doesn't dominate things measured 0–1).
        2. We fit a `NearestNeighbors` index using **cosine distance** — this measures the
           *shape* of the audio profile rather than its magnitude.
        3. Given a seed song, we pull its feature vector and ask the index for its k closest
           neighbors.

        **Limitations worth knowing:**
        - Audio features alone don't capture genre. A high-energy song might get matched
          with metal, pop, and dancehall all at once. Genre filtering helps.
        - The dataset is from October 2022, so newer songs aren't findable by name.
        - Recommendations are similarity-based, not personalized — there's no learning
          from your listening history.
        """
    )
