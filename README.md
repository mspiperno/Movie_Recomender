# 🎬 Movie Recommender

A content-based movie recommendation system. Given a movie you have watched, it suggests the most similar movies by comparing plot overviews, genres, keywords, cast, and director.

## How it works

1. **Loading and merging**: the movies dataset and the cast/crew dataset are joined on the movie title.
2. **Cleaning**: rows with missing values are dropped and only the relevant columns are kept.
3. **Feature extraction** with `ast.literal_eval`: genres, keywords, and the top 5 cast members are parsed from JSON-like strings; the director is found in the crew list.
4. **Tags**: overview, genres, keywords, cast, and director are combined into one text per movie, then stemmed with the Porter stemmer so word variants are grouped together.
5. **Vectorization**: `CountVectorizer` with up to 5,000 features and English stopword removal.
6. **Similarity**: cosine similarity is computed between all movies, and the 5 closest matches are returned.

## Tech stack

- Python 3
- pandas, NumPy
- scikit-learn (`CountVectorizer`, `cosine_similarity`)
- NLTK (`PorterStemmer`)

## Dataset

The following files are expected in `data/`:

- `dataset_filmes.csv`: columns `movie_id`, `title`, `overview`, `genres`, `keywords`
- `dataset_elenco.csv`: columns `title`, `cast`, `crew` (and optionally `movie_id`)

> Source: _[add source, e.g. TMDB 5000 Movie Dataset on Kaggle]_. Check the dataset's license before redistributing it.

Large data files are not versioned in Git (see `.gitignore`). Download them from the original source instead.

## Getting started

```bash
git clone https://github.com/YOUR_USERNAME/movie-recommender.git
cd movie-recommender
pip install -r requirements.txt
python src/recommender.py
```

Type a movie title in English and the program will print 5 recommendations.

The original step-by-step notebook is available in `notebooks/` if you want to follow the process interactively.

## Limitations

- Search requires the exact title (case-insensitive) in English.
- Recommendations are content-based only; user ratings are not used.
- Only the first 5 cast members of each movie are included in the comparison.

## Roadmap

- [ ] Web interface (Streamlit or Gradio)
- [ ] Fuzzy title search with suggestions when a title is not found
- [ ] Automated tests for the extraction functions

## Author

**Your Name** · [LinkedIn](#) · [GitHub](https://github.com/YOUR_USERNAME)

## License

Distributed under the MIT License. See `LICENSE` for details.
