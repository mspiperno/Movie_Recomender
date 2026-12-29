"""Sistema de recomendação de filmes baseado em similaridade de cosseno.

Versão em script do notebook original (Google Colab), sem dependência do Drive.
Os CSVs devem estar em data/ (dataset_filmes.csv e dataset_elenco.csv).
"""

import ast
from pathlib import Path

import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
COLUNAS_ELENCO = 5          # quantos atores considerar por filme
MAX_FEATURES = 5000         # tamanho máximo do vocabulário


def extrair_nomes(obj, limite=None):
    """Converte a string JSON-like da coluna em lista com os valores de 'name'."""
    nomes = []
    for item in ast.literal_eval(obj):
        nomes.append(item["name"])
        if limite and len(nomes) == limite:
            break
    return nomes


def extrair_diretor(obj):
    """Retorna o nome do primeiro diretor encontrado na equipe técnica."""
    for item in ast.literal_eval(obj):
        if item["job"] == "Director":
            return [item["name"]]
    return []


def carregar_dados(data_dir=DATA_DIR):
    filmes = pd.read_csv(data_dir / "dataset_filmes.csv")
    elenco = pd.read_csv(data_dir / "dataset_elenco.csv")
    # Evita colunas movie_id_x / movie_id_y caso o arquivo de elenco também tenha movie_id
    elenco = elenco.drop(columns=["movie_id"], errors="ignore")
    df = filmes.merge(elenco, on="title")
    df = df[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]]
    return df.dropna().reset_index(drop=True)


def preparar(df):
    """Limpa as colunas e gera a coluna 'tags' usada na vetorização."""
    df = df.copy()
    df["genres"] = df["genres"].apply(extrair_nomes)
    df["keywords"] = df["keywords"].apply(extrair_nomes)
    df["cast"] = df["cast"].apply(lambda x: extrair_nomes(x, limite=COLUNAS_ELENCO))
    df["crew"] = df["crew"].apply(extrair_diretor)
    df["overview"] = df["overview"].apply(str.split)

    # Remove espaços dentro de nomes próprios: "Sam Worthington" -> "SamWorthington"
    for col in ["genres", "keywords", "cast", "crew"]:
        df[col] = df[col].apply(lambda lista: [i.replace(" ", "") for i in lista])

    df["tags"] = df["overview"] + df["genres"] + df["keywords"] + df["cast"] + df["crew"]
    df["tags"] = df["tags"].apply(lambda lista: " ".join(lista).lower())

    stemmer = PorterStemmer()
    df["tags"] = df["tags"].apply(lambda texto: " ".join(stemmer.stem(p) for p in texto.split()))

    return df[["movie_id", "title", "tags"]].reset_index(drop=True)


class Recomendador:
    def __init__(self, df):
        self.df = df
        vetorizador = CountVectorizer(max_features=MAX_FEATURES, stop_words="english")
        vetores = vetorizador.fit_transform(df["tags"]).toarray()
        self.similaridades = cosine_similarity(vetores)

    def recomendar(self, titulo, n=5):
        """Retorna os n filmes mais semelhantes ao título informado."""
        encontrados = self.df.index[self.df["title"].str.lower() == titulo.strip().lower()]
        if len(encontrados) == 0:
            raise ValueError(
                f'O filme "{titulo}" não foi encontrado. Verifique se o nome está correto (em inglês).'
            )
        idx = encontrados[0]
        ranking = sorted(enumerate(self.similaridades[idx]), key=lambda x: x[1], reverse=True)
        # ranking[0] é o próprio filme, por isso começamos em 1
        return [self.df.iloc[i]["title"] for i, _ in ranking[1 : n + 1]]


def main():
    print("Carregando dados e treinando o modelo...")
    recomendador = Recomendador(preparar(carregar_dados()))

    filme = input("Qual filme você assistiu e quer recomendações de similares? ")
    try:
        recomendados = recomendador.recomendar(filme)
    except ValueError as erro:
        print(erro)
        return

    print(f'\nRecomendações para quem assistiu "{filme.strip()}":')
    for titulo in recomendados:
        print(f"- {titulo}")


if __name__ == "__main__":
    main()
