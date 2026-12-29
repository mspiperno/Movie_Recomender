# 🎬 Movie Recommender

A content-based movie recommendation system. Given a movie you have already watched, it suggests the most similar movies by comparing plot overviews, genres, keywords, cast, and director.

## How it works

1. **Loading and merging**: the movies dataset and the cast/crew dataset are joined on the movie title.
2. **Cleaning**: rows with missing values are removed and only the relevant columns are kept.
3. **Feature extraction** with `ast.literal_eval`: genres, keywords, and the top 5 cast members are extracted from JSON-formatted strings; the director is found in the crew list.
4. **Tags**: overview, genres, keywords, cast, and director are combined into a single text per movie, then stemmed with the Porter stemmer to group word variations together.
5. **Vectorization**: `CountVectorizer` with up to 5,000 features and English stopword removal (words that would not help the recommender).
6. **Similarity**: cosine similarity is computed between all movies, and the 5 closest matches are returned.

## Tech stack

- Python 3
- pandas, NumPy
- scikit-learn (`CountVectorizer`, `cosine_similarity`)
- NLTK (`PorterStemmer`)

## Dataset

The following files must be placed in the `datasets/` folder:

- `dataset_filmes.csv`: columns `movie_id`, `title`, `overview`, `genres`, `keywords`
- `dataset_elenco.csv`: columns `title`, `cast`, `crew` (and optionally `movie_id`)

Source: [TMDB Developer Docs](https://developer.themoviedb.org/docs).

Large data files are not versioned in Git (see `.gitignore`). Download them directly from the original source.

## Getting started

```bash
git clone https://github.com/mspiperno/movie-recommender.git
cd movie-recommender
pip install -r requirements.txt
python src/recommender.py
```

Type a movie title in English and the program will print 5 recommendations.

The code is in `src/recommender.py`.

## Limitations

- Search requires the exact title (case-insensitive) and in English.
- Recommendations are based on content only; user ratings are not used.
- Only the first 5 cast members of each movie are included in the comparison.

## Author

**Marina Piperno**
· [LinkedIn](https://www.linkedin.com/in/marina-piperno-278771190/)
· [GitHub](https://github.com/mspiperno)
