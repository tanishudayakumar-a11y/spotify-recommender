"""
Demo: try the recommender on a few seed tracks.

Run:
    python demo.py
"""

from recommender import SpotifyRecommender


def main():
    rec = SpotifyRecommender("data/spotify_tracks.csv")
    rec.fit()

    print("\n--- Recs for Heat Waves ---")
    print(rec.recommend_by_name("Heat Waves", artist="Glass Animals", k=5))

    print("\n--- Recs for good 4 u ---")
    print(rec.recommend_by_name("good 4 u", artist="Olivia Rodrigo", k=5))

    print("\n--- Recs for Levitating ---")
    print(rec.recommend_by_name("Levitating", artist="Dua Lipa", k=5))

    # Live API lookup (works for any song, even ones not in the dataset).
    # Uncomment after you've set up your .env file:
    # print("\n--- Recommendations via Spotify API ---")
    # print(rec.recommend_by_spotify_search("Espresso", artist="Sabrina Carpenter", k=10))


if __name__ == "__main__":
    main()
