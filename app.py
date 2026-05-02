"""
Sonic — Spotify-inspired song recommendation app.

Run locally:
    streamlit run app.py
"""

import streamlit as st
import streamlit.components.v1 as components

from recommender import SpotifyRecommender


# ---------- page config ----------

st.set_page_config(
    page_title="Sonic — find songs that feel like the ones you love",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- styling ----------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* --- global --- */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background: #000000;
        color: #FFFFFF;
    }

    /* sidebar */
    [data-testid="stSidebar"] {
        background: #0a0a0a;
        border-right: 1px solid #1a1a1a;
    }
    [data-testid="stSidebar"] * {
        color: #e5e5e5 !important;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
    }

    /* hide top bar / footer */
    #MainMenu, footer, header {visibility: hidden;}
    .stDeployButton {display: none;}

    /* --- typography --- */
    .hero-title {
        font-size: 3.5rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.04em;
        margin-bottom: 0.25rem;
        line-height: 1;
    }
    .hero-title .accent {
        color: #1DB954;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #a3a3a3;
        margin-bottom: 2.5rem;
        max-width: 640px;
        line-height: 1.5;
    }
    .section-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #737373;
        margin-bottom: 0.6rem;
    }

    /* --- seed pill --- */
    .seed-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.7rem 1.1rem;
        background: #121212;
        border: 1px solid #262626;
        border-radius: 999px;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
    }
    .seed-pill .seed-name {
        color: #FFFFFF;
        font-weight: 600;
    }
    .seed-pill .seed-artist {
        color: #a3a3a3;
    }
    .seed-pill .seed-genre {
        font-size: 0.75rem;
        color: #1DB954;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }

    /* --- recommendation cards --- */
    .rec-card {
        background: #121212;
        border: 1px solid #1f1f1f;
        border-radius: 16px;
        padding: 1rem;
        margin-bottom: 1.2rem;
        transition: background 0.15s ease, border-color 0.15s ease;
    }
    .rec-card:hover {
        background: #1a1a1a;
        border-color: #2e2e2e;
    }
    .rec-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.85rem 0 0.6rem 0;
        align-items: center;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        white-space: nowrap;
    }
    .badge-genre {
        background: #1f1f1f;
        color: #a3a3a3;
        border: 1px solid #2e2e2e;
    }
    .badge-popularity {
        background: #1f1f1f;
        color: #a3a3a3;
        border: 1px solid #2e2e2e;
    }
    .badge-match {
        background: rgba(29, 185, 84, 0.12);
        color: #1DB954;
        border: 1px solid rgba(29, 185, 84, 0.3);
    }
    .why-text {
        color: #737373;
        font-size: 0.82rem;
        line-height: 1.4;
        margin-top: 0.5rem;
        font-style: normal;
    }

    /* --- buttons --- */
    .stButton > button {
        background: #1DB954 !important;
        color: #000000 !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        padding: 0.5rem 1.2rem !important;
        transition: background 0.15s ease, transform 0.15s ease !important;
    }
    .stButton > button:hover {
        background: #1ed760 !important;
        transform: scale(1.02);
    }
    .stButton > button[kind="secondary"], [data-testid="stSidebar"] .stButton > button {
        background: #1f1f1f !important;
        color: #FFFFFF !important;
        font-weight: 500 !important;
        text-align: left !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #2e2e2e !important;
    }

    /* --- form inputs --- */
    .stTextInput > div > div > input,
    .stTextArea textarea {
        background: #1a1a1a !important;
        color: #FFFFFF !important;
        border: 1px solid #262626 !important;
        border-radius: 8px !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #1DB954 !important;
        box-shadow: 0 0 0 1px #1DB954 !important;
    }
    .stRadio > div, .stCheckbox > label {
        color: #e5e5e5 !important;
    }
    .stSlider [data-baseweb="slider"] {
        color: #1DB954 !important;
    }

    /* --- expander --- */
    .streamlit-expanderHeader {
        background: #121212 !important;
        border: 1px solid #1f1f1f !important;
        border-radius: 12px !important;
        color: #FFFFFF !important;
    }
    .streamlit-expanderContent {
        background: #0a0a0a !important;
        border: 1px solid #1f1f1f !important;
        border-top: none !important;
        border-radius: 0 0 12px 12px !important;
    }

    /* --- divider --- */
    hr {
        border-color: #1f1f1f !important;
    }

    /* --- mobile responsive --- */
    @media (max-width: 768px) {
        .hero-title { font-size: 2.5rem; }
        .hero-subtitle { font-size: 0.9rem; margin-bottom: 1.5rem; }
        .seed-pill { font-size: 0.85rem; padding: 0.5rem 0.9rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- cached data ----------

@st.cache_resource(show_spinner="Loading the recommender...")
def load_recommender():
    rec = SpotifyRecommender("data/spotify_tracks.csv")
    rec.fit()
    return rec


@st.cache_data(show_spinner=False)
def get_recs_single(seed_song, seed_artist, k, same_genre, language_aware, popularity_band):
    rec = load_recommender()
    return rec.recommend_by_name(
        seed_song, artist=seed_artist or None, k=k,
        same_genre_only=same_genre,
        language_aware=language_aware,
        popularity_band=popularity_band,
    )


@st.cache_data(show_spinner=False)
def get_recs_multi(seeds_tuple, k, same_genre, language_aware, popularity_band):
    rec = load_recommender()
    seeds = [{"name": n, "artist": a} for n, a in seeds_tuple if n.strip()]
    return rec.recommend_by_centroid(
        seeds, k=k,
        same_genre_only=same_genre,
        language_aware=language_aware,
        popularity_band=popularity_band,
    )


# ---------- header ----------

st.markdown(
    '<div class="hero-title">Son<span class="accent">i</span>c</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-subtitle">Find songs that feel like the ones you love. '
    'Language-aware recommendations matched on audio fingerprint, popularity, and mood.</div>',
    unsafe_allow_html=True,
)


# ---------- sidebar ----------

with st.sidebar:
    st.markdown('<div class="section-label">Mode</div>', unsafe_allow_html=True)
    mode = st.radio(
        " ",
        options=["Single song", "Blend multiple songs"],
        label_visibility="collapsed",
        help="Multi-song mode averages the audio fingerprint across several tracks.",
    )

    st.markdown("")
    st.markdown('<div class="section-label">Seed</div>', unsafe_allow_html=True)

    if mode == "Single song":
        seed_song = st.text_input("Song name", value="Heat Waves",
                                  help="Partial matches work — 'blinding' finds 'Blinding Lights'.")
        seed_artist = st.text_input("Artist (optional)", value="Glass Animals")
        seeds_tuple = ()
    else:
        st.caption("Enter 2–5 songs. We'll find recommendations from their average vibe.")
        defaults = [
            ("Heat Waves", "Glass Animals"),
            ("good 4 u", "Olivia Rodrigo"),
            ("As It Was", "Harry Styles"),
            ("", ""),
            ("", ""),
        ]
        seeds_tuple = tuple(
            (
                st.text_input(f"Song {i+1}", key=f"song_{i}", value=defaults[i][0]),
                st.text_input(f"Artist {i+1}", key=f"artist_{i}", value=defaults[i][1]),
            )
            for i in range(5)
        )
        seed_song = ""
        seed_artist = ""

    st.markdown("")
    st.markdown('<div class="section-label">Tuning</div>', unsafe_allow_html=True)
    k = st.slider("Number of recommendations", min_value=4, max_value=20, value=8, step=2)
    popularity_band = st.slider(
        "Popularity match strength",
        min_value=10, max_value=60, value=25, step=5,
        help="Lower = stricter (recs match seed's popularity tier closely). "
             "Higher = looser (allow more variation).",
    )
    language_aware = st.checkbox(
        "Same language only",
        value=True,
        help="Restrict recommendations to the same language family as the seed.",
    )
    same_genre = st.checkbox(
        "Same genre only",
        value=False,
        help="Strictest filter — only recommend within the seed's exact genre.",
    )

    st.markdown("---")
    st.markdown('<div class="section-label">Try these</div>', unsafe_allow_html=True)
    examples = [
        ("Weightless", "Marconi Union"),
        ("Blinding Lights", "The Weeknd"),
        ("good 4 u", "Olivia Rodrigo"),
        ("Sunflower", "Post Malone"),
    ]
    for ex_song, ex_artist in examples:
        if st.button(f"{ex_song} — {ex_artist}", key=f"ex_{ex_song}", use_container_width=True):
            st.session_state["_example_song"] = ex_song
            st.session_state["_example_artist"] = ex_artist
            st.rerun()

    if "_example_song" in st.session_state:
        seed_song = st.session_state.pop("_example_song")
        seed_artist = st.session_state.pop("_example_artist")
        mode = "Single song"

    st.markdown("---")
    st.caption("Built as a sophomore portfolio project. [GitHub](https://github.com/tanishudayakumar-a11y/spotify-recommender)")


# ---------- helpers ----------

def render_seed_pill(track_name: str, artists: str, genre: str) -> str:
    return (
        f'<span class="seed-pill">'
        f'<span class="seed-name">{track_name}</span>'
        f'<span class="seed-artist">{artists}</span>'
        f'<span class="seed-genre">{genre}</span>'
        f'</span>'
    )


def render_card(track) -> None:
    """Render one recommendation card with a Spotify embed."""
    embed_url = f"https://open.spotify.com/embed/track/{track['track_id']}?utm_source=generator&theme=0"
    components.iframe(embed_url, height=152, scrolling=False)

    similarity_pct = round(track["similarity"] * 100, 1)
    popularity = int(track["popularity"])

    st.markdown(
        f'<div class="rec-meta">'
        f'<span class="badge badge-match">{similarity_pct}% match</span>'
        f'<span class="badge badge-genre">{track["track_genre"]}</span>'
        f'<span class="badge badge-popularity">popularity {popularity}</span>'
        f'</div>'
        f'<div class="why-text">{track["why"]}</div>',
        unsafe_allow_html=True,
    )


# ---------- main ----------

# Validate input
if mode == "Single song" and not seed_song.strip():
    st.markdown('<div style="color:#737373; padding-top:2rem;">Enter a song name in the sidebar to get started.</div>', unsafe_allow_html=True)
    st.stop()

if mode != "Single song":
    valid_seeds = [(n, a) for n, a in seeds_tuple if n.strip()]
    if len(valid_seeds) < 2:
        st.markdown('<div style="color:#737373; padding-top:2rem;">Enter at least 2 songs in the sidebar to blend their vibes.</div>', unsafe_allow_html=True)
        st.stop()

# Show seed
if mode == "Single song":
    rec = load_recommender()
    seed_info = rec.get_seed_info(seed_song, artist=seed_artist or None)
    if seed_info is None:
        st.markdown(
            f'<div style="color:#ef4444; padding-top:1rem;">'
            f'No match for "{seed_song}". Try a different spelling or pick from "Try these" in the sidebar.'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.stop()
    st.markdown('<div class="section-label">Recommending songs that feel like</div>', unsafe_allow_html=True)
    st.markdown(
        render_seed_pill(seed_info["track_name"], seed_info["artists"], seed_info["track_genre"]),
        unsafe_allow_html=True,
    )
else:
    st.markdown('<div class="section-label">Blending the vibe of</div>', unsafe_allow_html=True)
    pills = "".join(
        render_seed_pill(s, a, "")
        for s, a in [(s, a) for s, a in seeds_tuple if s.strip()]
    )
    st.markdown(pills, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Compute recs
try:
    with st.spinner("Finding similar songs..."):
        if mode == "Single song":
            recs = get_recs_single(seed_song, seed_artist, k, same_genre, language_aware, popularity_band)
        else:
            recs = get_recs_multi(seeds_tuple, k, same_genre, language_aware, popularity_band)
except Exception as e:
    st.markdown(f'<div style="color:#ef4444">Error: {e}</div>', unsafe_allow_html=True)
    st.stop()

if recs.empty:
    st.markdown(
        '<div style="color:#737373; padding-top:1rem;">'
        'No recommendations matched. Try loosening the filters '
        '(higher popularity band, uncheck same-genre/same-language).'
        '</div>',
        unsafe_allow_html=True,
    )
    st.stop()


# ---------- render results ----------

st.markdown('<div class="section-label">Recommendations</div>', unsafe_allow_html=True)
st.caption(f"Top {len(recs)} matches, ranked by audio similarity within filter constraints.")

# 2-column grid
cols_per_row = 2
for i in range(0, len(recs), cols_per_row):
    cols = st.columns(cols_per_row, gap="medium")
    for col, (_, track) in zip(cols, recs.iloc[i:i + cols_per_row].iterrows()):
        with col:
            render_card(track)


# ---------- footer ----------

st.markdown("<br>", unsafe_allow_html=True)
with st.expander("How does this work"):
    st.markdown(
        """
        Sonic ranks songs by how closely their audio fingerprint matches your seed,
        but it filters the candidate pool first so you don't get random unrelated hits.

        **The pipeline**

        1. Each track is described by a 9-dimensional vector: danceability, energy, valence,
           acousticness, instrumentalness, liveness, speechiness, tempo, loudness.
        2. Features are standardized so tempo (in BPM) doesn't dominate the others (which sit on a 0–1 scale).
        3. The candidate pool is filtered by:
           - **Language** — inferred from the seed's genre tag (j-pop → Japanese, mandopop → Mandarin, latino → Spanish, etc.). English is the default for unmapped genres.
           - **Popularity tier** — only recommend tracks within a configurable popularity band of the seed. Searching for an indie B-side won't return a Top 40 hit.
           - **Genre** — optional strict filter for matching the seed's exact genre.
        4. Within the filtered pool, songs are ranked by cosine similarity to the seed's audio vector.
        5. For each recommendation, the system reports which features matched most closely.

        **Why language and popularity filters matter**

        Audio features alone can't tell English pop apart from Spanish reggaeton if their
        energy and danceability are similar. Genre-based language inference fixes that.
        Popularity matching prevents the algorithm from defaulting to whatever's trending
        regardless of how niche the seed actually is.

        **Stack**

        scikit-learn (NearestNeighbors, StandardScaler), pandas, Streamlit, Spotify embed widget.
        """
    )
