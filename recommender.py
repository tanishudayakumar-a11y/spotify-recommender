"""
Mini Spotify Recommender
------------------------
Language-aware, popularity-matched song recommender based on audio features.

Pipeline:
  1. Match seed track in the dataset (partial-match on name + optional artist)
  2. Filter the candidate pool to:
       - Same language as the seed (inferred from genre)
       - Similar popularity level (within +/- band)
  3. Rank by cosine distance over the 9-dimensional audio-feature space
  4. Generate a short "why this match" explanation per recommendation
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# The 9 numeric audio features we model on.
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

# --- Genre -> language inference ---------------------------------------------
# The dataset's genre tags often encode language. We use this to keep
# recommendations in the same language family as the seed.

LANGUAGE_GENRES = {
    "zh": {"mandopop", "cantopop", "chinese"},
    "ja": {"j-pop", "j-rock", "j-dance", "j-idol", "anime"},
    "ko": {"k-pop"},
    "es": {"latino", "latin", "spanish", "salsa", "tango", "reggaeton"},
    "pt": {"brazil", "mpb", "samba", "sertanejo", "forro", "pagode"},
    "fr": {"french", "chanson"},
    "de": {"german"},
    "sv": {"swedish"},
    "tr": {"turkish"},
    "fa": {"iranian"},
    "ms": {"malay"},
    "in": {"indian"},  # Hindi/Indian
}

# Reverse lookup: genre -> language code (default 'en' for unmapped genres).
GENRE_TO_LANG = {g: lang for lang, gs in LANGUAGE_GENRES.items() for g in gs}

# Human-readable feature names for explanations.
FEATURE_LABELS = {
    "danceability": "danceability",
    "energy": "energy",
    "valence": "mood",
    "acousticness": "acoustic feel",
    "instrumentalness": "instrumentation",
    "liveness": "live feel",
    "speechiness": "vocal delivery",
}


def infer_language(genre: str) -> str:
    """Map a genre to a language code. Default to English."""
    return GENRE_TO_LANG.get(genre.lower(), "en")


def language_compatible_genres(language: str, all_genres: pd.Series) -> set:
    """Return the set of genres that fall within the given language."""
    if language == "en":
        # English: everything not explicitly tagged as another language.
        non_english = set().union(*LANGUAGE_GENRES.values())
        return set(all_genres) - non_english
    return LANGUAGE_GENRES.get(language, set())


def explain_match(seed_features: pd.Series, rec_features: pd.Series, seed_genre: str, rec_genre: str) -> str:
    """Generate a short explanation of why this rec was chosen.

    Looks at which audio features matched most closely and reports the top 2.
    """
    # Compute per-feature differences (excluding tempo and loudness which are on different scales)
    diffs = {
        f: abs(seed_features[f] - rec_features[f])
        for f in AUDIO_FEATURES
        if f not in ("tempo", "loudness")
    }
    top_matches = sorted(diffs.items(), key=lambda x: x[1])[:2]

    parts = ["Matched on " + " and ".join(FEATURE_LABELS[f] for f, _ in top_matches)]

    # Tempo callout: very close tempo is musically meaningful
    tempo_diff = abs(seed_features["tempo"] - rec_features["tempo"])
    if tempo_diff < 5:
        parts.append(f"same tempo ({int(rec_features['tempo'])} BPM)")
    elif tempo_diff < 15:
        parts.append("similar tempo")

    # Genre callout
    if seed_genre == rec_genre:
        parts.append(f"same genre ({rec_genre})")

    return ", ".join(parts)


class SpotifyRecommender:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df: Optional[pd.DataFrame] = None
        self.scaler: Optional[StandardScaler] = None
        self.nn: Optional[NearestNeighbors] = None

    # ---------- setup ----------

    def fit(self) -> None:
        df = pd.read_csv(self.csv_path)
        df = df.dropna(subset=AUDIO_FEATURES + ["track_id", "track_name", "artists", "popularity"])
        # Dedupe by song+artist
        df = df.drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)
        # Add language column for filtering
        df["language"] = df["track_genre"].apply(infer_language)
        self.df = df

        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(df[AUDIO_FEATURES].values)
        self._features_scaled = X

        # Pull a wide candidate pool so language + popularity filters still leave enough.
        self.nn = NearestNeighbors(n_neighbors=500, metric="cosine", algorithm="brute")
        self.nn.fit(X)

        print(f"Indexed {len(df):,} tracks across {len(AUDIO_FEATURES)} features.")

    # ---------- queries ----------

    def recommend_by_name(self, name: str, artist: Optional[str] = None, k: int = 10,
                          same_genre_only: bool = False,
                          language_aware: bool = True,
                          popularity_band: int = 25) -> pd.DataFrame:
        """Recommend songs similar to a single seed.

        Args:
          name: Partial-match song name.
          artist: Optional artist filter.
          k: How many recommendations.
          same_genre_only: If True, restrict to seed's exact genre.
          language_aware: If True, restrict to seed's inferred language.
          popularity_band: Recs must be within +/- this many points of seed popularity.
        """
        assert self.df is not None, "Call fit() first."

        seed = self._lookup_seed(name, artist)
        if seed is None:
            raise ValueError(
                f"'{name}' not found in dataset (try removing artist filter or check spelling)."
            )

        return self._recommend_from_seed(
            seed, k=k,
            same_genre_only=same_genre_only,
            language_aware=language_aware,
            popularity_band=popularity_band,
        )

    def recommend_by_centroid(self, seed_inputs: List[dict], k: int = 10,
                              same_genre_only: bool = False,
                              language_aware: bool = True,
                              popularity_band: int = 25) -> pd.DataFrame:
        """Recommend from the average vibe of multiple seed songs."""
        assert self.df is not None

        seeds = []
        for entry in seed_inputs:
            s = self._lookup_seed(entry["name"], entry.get("artist"))
            if s is not None:
                seeds.append(s)

        if not seeds:
            raise ValueError("None of the seed songs matched the dataset.")

        # Average the audio feature vectors
        seed_vectors = np.array([s[AUDIO_FEATURES].values.astype(float) for s in seeds])
        centroid = seed_vectors.mean(axis=0)
        # Synthetic seed for explanation purposes
        synth_seed = pd.Series(dict(zip(AUDIO_FEATURES, centroid)))
        # Use most common genre and average popularity
        synth_seed["track_genre"] = max(
            (s["track_genre"] for s in seeds),
            key=[s["track_genre"] for s in seeds].count,
        )
        synth_seed["popularity"] = float(np.mean([s["popularity"] for s in seeds]))
        synth_seed["language"] = max(
            (s["language"] for s in seeds),
            key=[s["language"] for s in seeds].count,
        )
        synth_seed["track_id"] = "centroid"

        seed_ids_to_exclude = [s["track_id"] for s in seeds]
        return self._recommend_from_seed(
            synth_seed, k=k,
            same_genre_only=same_genre_only,
            language_aware=language_aware,
            popularity_band=popularity_band,
            exclude_ids=seed_ids_to_exclude,
        )

    def get_seed_info(self, name: str, artist: Optional[str] = None) -> Optional[dict]:
        s = self._lookup_seed(name, artist)
        if s is None:
            return None
        return {
            "track_id": s["track_id"],
            "track_name": s["track_name"],
            "artists": s["artists"],
            "track_genre": s["track_genre"],
            "popularity": int(s["popularity"]),
            "language": s["language"],
        }

    def search_dataset(self, query: str, limit: int = 20) -> pd.DataFrame:
        """Autocomplete-style search for the seed picker."""
        assert self.df is not None
        if not query:
            return self.df.head(0)
        mask = self.df["track_name"].str.lower().str.contains(query.lower(), regex=False, na=False)
        return self.df[mask].head(limit)[["track_id", "track_name", "artists", "track_genre", "popularity"]]

    # ---------- core recommendation ----------

    def _recommend_from_seed(self, seed: pd.Series, k: int,
                             same_genre_only: bool,
                             language_aware: bool,
                             popularity_band: int,
                             exclude_ids: Optional[List[str]] = None) -> pd.DataFrame:
        assert self.nn is not None and self.scaler is not None and self.df is not None

        # Build candidate filter mask
        candidate_mask = pd.Series(True, index=self.df.index)
        if exclude_ids:
            candidate_mask &= ~self.df["track_id"].isin(exclude_ids)
        if "track_id" in seed and seed["track_id"] != "centroid":
            candidate_mask &= self.df["track_id"] != seed["track_id"]

        # Language filter
        if language_aware:
            seed_lang = seed.get("language", infer_language(seed["track_genre"]))
            allowed_genres = language_compatible_genres(seed_lang, self.df["track_genre"])
            candidate_mask &= self.df["track_genre"].isin(allowed_genres)

        # Same-genre filter (overrides language with stricter filter)
        if same_genre_only:
            candidate_mask &= self.df["track_genre"] == seed["track_genre"]

        # Popularity band filter
        seed_pop = float(seed["popularity"])
        candidate_mask &= (self.df["popularity"] - seed_pop).abs() <= popularity_band

        candidates = self.df[candidate_mask]

        # If filters are too strict, relax popularity gradually
        relaxed_band = popularity_band
        while len(candidates) < k * 3 and relaxed_band < 60:
            relaxed_band += 10
            candidate_mask = pd.Series(True, index=self.df.index)
            if exclude_ids:
                candidate_mask &= ~self.df["track_id"].isin(exclude_ids)
            if "track_id" in seed and seed["track_id"] != "centroid":
                candidate_mask &= self.df["track_id"] != seed["track_id"]
            if language_aware:
                seed_lang = seed.get("language", infer_language(seed["track_genre"]))
                allowed_genres = language_compatible_genres(seed_lang, self.df["track_genre"])
                candidate_mask &= self.df["track_genre"].isin(allowed_genres)
            if same_genre_only:
                candidate_mask &= self.df["track_genre"] == seed["track_genre"]
            candidate_mask &= (self.df["popularity"] - seed_pop).abs() <= relaxed_band
            candidates = self.df[candidate_mask]

        if candidates.empty:
            return pd.DataFrame(columns=[
                "track_id", "track_name", "artists", "track_genre",
                "popularity", "similarity", "why",
            ])

        # Compute similarity over the candidate subset only
        candidate_indices = candidates.index.values
        candidate_features = self._features_scaled[candidate_indices]
        seed_features_scaled = self.scaler.transform(seed[AUDIO_FEATURES].values.reshape(1, -1))[0]

        # Cosine similarity
        norms = np.linalg.norm(candidate_features, axis=1) * np.linalg.norm(seed_features_scaled)
        norms[norms == 0] = 1e-9
        similarities = candidate_features @ seed_features_scaled / norms

        # Take top-k
        top_idx = np.argsort(-similarities)[:k]
        recs = candidates.iloc[top_idx].copy()
        recs["similarity"] = similarities[top_idx]

        # Generate per-rec explanations
        recs["why"] = recs.apply(
            lambda row: explain_match(seed, row, seed["track_genre"], row["track_genre"]),
            axis=1,
        )

        return recs[[
            "track_id", "track_name", "artists", "track_genre",
            "popularity", "similarity", "why",
        ]].reset_index(drop=True)

    # ---------- internals ----------

    def _lookup_seed(self, name: str, artist: Optional[str]) -> Optional[pd.Series]:
        assert self.df is not None
        mask = self.df["track_name"].str.lower().str.contains(name.lower(), regex=False, na=False)
        if artist:
            mask &= self.df["artists"].str.lower().str.contains(artist.lower(), na=False)
        matches = self.df[mask]
        if matches.empty:
            return None
        # Prefer the most popular match if multiple
        return matches.sort_values("popularity", ascending=False).iloc[0]
