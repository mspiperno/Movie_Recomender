### Installing packages and loading data

# Imports
import ast
import nltk
import sklearn
import numpy as np
import pandas as pd
from pathlib import Path
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
pd.options.mode.chained_assignment = None

# Data folder: the CSV files are in data/, next to the src/ folder
pasta = Path(__file__).resolve().parent.parent / 'data'
df_filmes = pd.read_csv(pasta / 'dataset_filmes.csv')
df_elenco = pd.read_csv(pasta / 'dataset_elenco.csv')

# Shape
print(df_filmes.shape)

# Shape
print(df_elenco.shape)

# View
print(df_filmes.head())

print(df_elenco.head())

## Data organization and cleaning

# Identify what the datasets have in common, remove nulls, handle the dictionaries and define the important columns

# Merge
df_filmes = df_filmes.merge(df_elenco, on = 'title')

# View
print(df_filmes.head())

# Info
df_filmes.info()

# Filter the dataframe and keep only the columns considered most relevant for the analysis
df_filmes = df_filmes[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]

print(df_filmes.head(10))

# Shape
print(df_filmes.shape)

# Check for null values
print(df_filmes.isnull().sum())

# Remove the rows with missing values
df_filmes.dropna(inplace = True)

# Validate the removal
print(df_filmes.isnull().sum())

# Check for duplicated values
print(df_filmes.duplicated().sum())

## Text processing with Abstract Syntax Trees

# https://docs.python.org/3/library/ast.html

# Some columns still contain unnecessary information, so we use this package to remove it

print(df_filmes.head())

# Conversion function
# We use ast.literal_eval(obj) to evaluate/convert the string obj into a Python data structure.

def converter(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L

# Apply the function to the dataset, on the movie genres column
df_filmes['genres'] = df_filmes['genres'].apply(converter)

print(df_filmes.head())

# Apply it to the keywords column of the movie
df_filmes['keywords'] = df_filmes['keywords'].apply(converter)

# Apply ast to the cast column, but extract only 5 cast members

# Conversion function
def converter3(obj):

    # Create an empty list called L to store the names.
    L = []

    # Initialize a counter to control the number of elements added to the list.
    counter = 0

    # Use ast.literal_eval to evaluate the string 'obj' and iterate over the resulting elements.
    for i in ast.literal_eval(obj):

        # Check whether the counter is different from 5.
        if counter != 5:

            # Add the value of the 'name' key of the current dictionary to the list L.
            L.append(i['name'])

            # Increment the counter.
            counter += 1
        else:

            # Stop the loop when the counter reaches 5.
            break

    # Return the list L with up to 5 names.
    return L

# Apply the function to the dataset, on the movie cast column
df_filmes['cast'] = df_filmes['cast'].apply(converter3)

print(df_filmes.tail())

# The function below extracts the name of the movie's director.

# Conversion function
def fetch_director(obj):

    # Create an empty list called L to store the director's name.
    L = []

    # Convert the string 'obj' into a Python object and iterate over its elements.
    for i in ast.literal_eval(obj):

        # Check whether the job ('job') of the current element is 'Director'.
        if i['job'] == 'Director':

            # Add the director's name (value of the 'name' key) to the list L.
            L.append(i['name'])

            # Stop the loop after finding the first director.
            break

    # Return the list L, containing the director's name.
    return L

# Apply the function to the dataset, on the movie crew column
df_filmes['crew'] = df_filmes['crew'].apply(fetch_director)

print(df_filmes.head())

# Split the overview string by whitespace
df_filmes['overview'] = df_filmes['overview'].apply(lambda x:x.split())

print(df_filmes.head())

# Replace spaces with empty strings (removes the space)
df_filmes['genres'] = df_filmes['genres'].apply(lambda x:[i.replace(" ","") for i in x])

# Replace spaces with empty strings (removes the space)
df_filmes['keywords'] = df_filmes['keywords'].apply(lambda x:[i.replace(" ","") for i in x])

# Replace spaces with empty strings (removes the space)
df_filmes['cast'] = df_filmes['cast'].apply(lambda x:[i.replace(" ","") for i in x])

# Remove the empty space
df_filmes['crew'] = df_filmes['crew'].apply(lambda x:[i.replace(" ","") for i in x])

print(df_filmes.head())

# Preparing the data for vectorization

# Create the tags column, a list of strings with the values of the other columns
df_filmes['tags'] =     df_filmes['overview'] + \
                        df_filmes['genres'] + \
                        df_filmes['keywords'] + \
                        df_filmes['cast'] + \
                        df_filmes['crew']

# Final dataset
df_filmes_novo = df_filmes[['movie_id', 'title', 'tags']]

#
df_filmes_novo['tags'] = df_filmes_novo['tags'].apply(lambda x:" ".join(x))
df_filmes_novo['tags'] = df_filmes_novo['tags'].apply(lambda x:x.lower())
parser_ps = PorterStemmer()

# Stemming function
def stem(text):

    # Create an empty list called y to store the words after stemming.
    y = []

    # Split the input string 'text' into words and iterate over them.
    for i in text.split():

        # Apply stemming to the current word 'i' and add the result to the list y.
        y.append(parser_ps.stem(i))

    # Return the processed words as a string, joined with spaces.
    return " ".join(y)

# Apply the function to the tags column
df_filmes_novo['tags'] = df_filmes_novo['tags'].apply(stem)
print(df_filmes_novo.head())

# Fix the formatting problem of the spaced-out characters in the tags column
df_filmes_novo['tags'] = df_filmes['overview'] + df_filmes['genres'] + df_filmes['keywords'] + df_filmes['cast'] + df_filmes['crew']
df_filmes_novo['tags'] = df_filmes_novo['tags'].apply(lambda x: " ".join(x).lower())
df_filmes_novo['tags'] = df_filmes_novo['tags'].apply(stem)

# Create the vectorizer with at most 5000 features
cv = CountVectorizer(max_features=5000, stop_words='english')

# Create the vectors for the tags
vectors = cv.fit_transform(df_filmes_novo['tags']).toarray()

# To display all the columns of the array
np.set_printoptions(threshold=np.inf)

# The vectors matrix represents the frequency of each word (after stemming) in each movie.
# 0: the word does not appear in the movie; 1: appears once; 2 or more: appears several times.
print(vectors.shape)
print(vectors[0])
print(vectors[1])

# Compute the similarity between the vectors (cosine similarity)
similaridades = cosine_similarity(vectors)

# Recommendation system

def sistema_recomendacao(movie):

    # Get the index of the movie passed as an argument (the one the user watched)
    index = df_filmes_novo[df_filmes_novo['title'] == movie].index[0]

    # Find the movies whose vectors are closest to the one passed as an argument
    distances = sorted(list(enumerate(similaridades[index])), reverse=True, key=lambda x: x[1])

    # Then take the 5 closest movies, i.e. the highest similarity
    for i in distances[1:6]:
        print(df_filmes_novo.iloc[i[0]].title)

print(df_filmes.head(50))

# Get the user's input
filme_usuario = input('Which movie did you watch and want similar recommendations for? ').strip()

# Check whether the movie exists in the dataset (ignoring uppercase/lowercase differences)
correspondencias = df_filmes_novo[df_filmes_novo['title'].str.lower() == filme_usuario.lower()]

if not correspondencias.empty:
    titulo_exato = correspondencias['title'].values[0]
    print(f'\nRecommendations for those who watched "{titulo_exato}":')
    sistema_recomendacao(titulo_exato)
else:
    print(f'\nSorry, the movie "{filme_usuario}" was not found in the database. Check whether the name is correct (in English).')
