# Mini Spotify Recommender

A weekend project: given a song you like, recommend 10 songs that "feel" similar based on Spotify's audio features (energy, danceability, valence, tempo, etc.).

## How it works

1. **Candidate pool** — a Kaggle dataset of ~114k Spotify tracks with pre-computed audio features. This is the universe of songs we can recommend.
2. **Seed lookup** — for any song you ask about, fetch its audio feature vector from the Spotify Web API.
3. **Similarity** — fit a `NearestNeighbors` index on the dataset (cosine distance), query with the seed vector, return the top-k matches.

The whole thing is ~150 lines of Python.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Get the dataset

Download from Kaggle: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

Save the CSV as `data/spotify_tracks.csv` in this folder.

### 3. Get Spotify API credentials

1. Go to https://developer.spotify.com/dashboard
2. Log in with your Spotify account, click "Create app"
3. Set redirect URI to `http://localhost:8888/callback` (you don't actually need it for this project, but it's required)
4. Copy your **Client ID** and **Client Secret**
5. Create a `.env` file in this folder:

```
SPOTIFY_CLIENT_ID=your_client_id_here
SPOTIFY_CLIENT_SECRET=your_client_secret_here
```

### 4. Run the demo

```bash
python demo.py
```

You'll see recommendations for a few seed tracks. Edit `demo.py` to try your own songs.

## Files

- `recommender.py` — core recommender class
- `demo.py` — runnable example
- `requirements.txt` — dependencies
- `data/` — drop the Kaggle CSV here

## Where to take it next

Once this works, here are bite-sized extensions that actually make it portfolio-worthy:

- **Genre filtering** — only recommend within a genre, or *across* a genre boundary on purpose
- **Playlist seed** — average the feature vectors of an entire playlist, recommend from that centroid
- **"Surprise me" mode** — recommend songs that are similar on most axes but different on one (e.g., same energy + tempo, very different valence)
- **Mood explorer** — let the user dial sliders for energy/valence/danceability and show what falls in that region
- **Web UI** — wrap it in Streamlit (literally 50 more lines) and you have a deployable demo
- **Evaluation** — pull your own Spotify "liked songs," hide 20% as a test set, see if the recommender surfaces them when seeded with the rest. This is the kind of thing that turns a project from "cute" to "you actually understand what you built."

## Conceptual gotchas worth knowing

- **Cosine vs Euclidean** — we use cosine because we care about the *direction* of the feature vector (the "shape" of the song), not the magnitude. Two songs at energy=0.8/dance=0.8 and energy=0.4/dance=0.4 should be considered similar in vibe even though their magnitudes differ.
- **Tempo is on a different scale** — it's in BPM (60-200) while the others are 0-1. We standardize all features before computing distances, otherwise tempo would dominate.
- **The Kaggle dataset has duplicates** — the same track sometimes appears under multiple albums. Deduplicate by `track_id` or you'll get weird results.
