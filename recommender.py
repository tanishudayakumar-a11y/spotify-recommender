"""
Mini Spotify Recommender
------------------------
Recommend songs based on audio-feature similarity.

Usage:
    rec = SpotifyRecommender("data/spotify_tracks.csv")
    rec.fit()
    rec.recommend_by_name("Bad Guy", artist="Billie Eilish", k=10)
    rec.recommend_by_spotify_id("3n3Ppam7vgaVa1iaRUc9Lp", k=10)
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials


# These are the 9 numeric audio features Spotify exposes.
# Tempo and loudness are on different scales than the rest (which are 0-1),
# so we scale everything before computing distances.
AUDIO_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "liveness",
    "speechiness",
    "tempo",
    "loudness",
]


@dataclass
class Track:
    """A minimal record for display."""
    track_id: str
    name: str
    artist: str
    features: np.ndarray

    def __repr__(self) -> str:
        return f"{self.name} — {self.artist}"


class SpotifyRecommender:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df: Optional[pd.DataFrame] = None
        self.scaler: Optional[StandardScaler] = None
        self.nn: Optional[NearestNeighbors] = None
        self._spotify: Optional[spotipy.Spotify] = None

    # ---------- setup ----------

    def fit(self) -> None:
        """Load the dataset, scale features, and build the nearest-neighbor index."""
        df = pd.read_csv(self.csv_path)

        # The Kaggle dataset's columns: track_id, artists, track_name, popularity,
        # danceability, energy, valence, ..., track_genre
        # Some rows have nulls in feature columns — drop them.
        df = df.dropna(subset=AUDIO_FEATURES + ["track_id", "track_name", "artists"])

        # Dedupe: same track can appear under multiple albums.
        df = df.drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)

        self.df = df

        # Standardize features so tempo (BPM, ~60-200) doesn't dominate
        # things like danceability (0-1).
        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(df[AUDIO_FEATURES].values)

        # Cosine distance: we care about the "shape" of the audio profile,
        # not its magnitude. Brute force is fine for ~100k tracks.
        self.nn = NearestNeighbors(n_neighbors=50, metric="cosine", algorithm="brute")
        self.nn.fit(X)

        print(f"Indexed {len(df):,} tracks across {len(AUDIO_FEATURES)} features.")

    # ---------- queries ----------

    def recommend_by_name(self, name: str, artist: Optional[str] = None, k: int = 10,
                          same_genre_only: bool = False) -> pd.DataFrame:
        """Look up a track by name in the local dataset, then recommend.

        If same_genre_only=True, only recommend tracks tagged with the seed's genre.
        """
        assert self.df is not None, "Call fit() first."

        mask = self.df["track_name"].str.lower().str.contains(name.lower(), regex=False, na=False)
        if artist:
            mask &= self.df["artists"].str.lower().str.contains(artist.lower())

        matches = self.df[mask]
        if matches.empty:
            print(f"'{name}' not found in dataset. Falling back to Spotify API...")
            return self.recommend_by_spotify_search(name, artist=artist, k=k)

        seed = matches.iloc[0]
        print(f"Seed: {seed['track_name']} — {seed['artists']} ({seed['track_genre']})")

        genre_filter = seed["track_genre"] if same_genre_only else None
        return self._recommend_from_features(
            seed[AUDIO_FEATURES].values, k=k,
            exclude_id=seed["track_id"], genre=genre_filter,
        )

    def recommend_by_spotify_id(self, track_id: str, k: int = 10) -> pd.DataFrame:
        """Fetch features for any track via the Spotify API, then recommend."""
        sp = self._get_spotify_client()
        feats = sp.audio_features([track_id])[0]
        if feats is None:
            raise ValueError(f"No audio features for track {track_id}")

        meta = sp.track(track_id)
        seed_name = meta["name"]
        seed_artist = ", ".join(a["name"] for a in meta["artists"])
        print(f"Seed (via API): {seed_name} — {seed_artist}")

        feature_vec = np.array([feats[f] for f in AUDIO_FEATURES])
        return self._recommend_from_features(feature_vec, k=k, exclude_id=track_id)

    def recommend_by_spotify_search(self, query: str, artist: Optional[str] = None, k: int = 10) -> pd.DataFrame:
        """Search Spotify for a track by name (+ optional artist), then recommend."""
        sp = self._get_spotify_client()
        q = f"track:{query}"
        if artist:
            q += f" artist:{artist}"
        results = sp.search(q=q, type="track", limit=1)
        items = results["tracks"]["items"]
        if not items:
            raise ValueError(f"No Spotify results for '{query}'")
        return self.recommend_by_spotify_id(items[0]["id"], k=k)

    # ---------- internals ----------

    def _recommend_from_features(self, features: np.ndarray, k: int,
                                  exclude_id: Optional[str] = None,
                                  genre: Optional[str] = None) -> pd.DataFrame:
        assert self.nn is not None and self.scaler is not None and self.df is not None

        x = self.scaler.transform(features.reshape(1, -1))
        # Pull lots of candidates so genre filtering still leaves enough.
        distances, indices = self.nn.kneighbors(x, n_neighbors=200)

        recs = self.df.iloc[indices[0]].copy()
        recs["similarity"] = 1 - distances[0]
        if exclude_id is not None:
            recs = recs[recs["track_id"] != exclude_id]
        if genre is not None:
            recs = recs[recs["track_genre"] == genre]
        recs = recs.head(k)

        return recs[["track_name", "artists", "track_genre", "similarity"]].reset_index(drop=True)

        return recs[["track_name", "artists", "track_genre", "similarity"]].reset_index(drop=True)

    def _get_spotify_client(self) -> spotipy.Spotify:
        if self._spotify is None:
            load_dotenv()
            client_id = os.getenv("SPOTIFY_CLIENT_ID")
            client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")
            if not client_id or not client_secret:
                raise RuntimeError(
                    "Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in your .env file."
                )
            auth = SpotifyClientCredentials(client_id=client_id, client_secret=client_secret)
            self._spotify = spotipy.Spotify(auth_manager=auth)
        return self._spotify
