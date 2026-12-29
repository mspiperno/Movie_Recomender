# 🎬 Recomendador de Filmes

Sistema de recomendação de filmes baseado em conteúdo. Dado um filme que você já assistiu, ele sugere os filmes mais parecidos, comparando sinopse, gêneros, palavras-chave, elenco e diretor.

## Como funciona

1. **Carregamento e merge**: o dataset de filmes e o de elenco/equipe são unidos pelo título.
2. **Limpeza**: linhas com valores nulos são removidas e apenas as colunas relevantes são mantidas.
3. **Extração de informações** com `ast.literal_eval`: gêneros, palavras-chave e os 5 primeiros atores são extraídos de strings no formato JSON; o diretor é encontrado na lista da equipe técnica.
4. **Tags**: sinopse, gêneros, palavras-chave, elenco e diretor são combinados em um único texto por filme, depois passam por stemming com o Porter stemmer para agrupar variações de palavras.
5. **Vetorização**: `CountVectorizer` com até 5.000 atributos e remoção de stopwords em inglês (palavras que não agregariam ao recomendador).
6. **Similaridade**: a similaridade de cosseno é calculada entre todos os filmes, e os 5 mais próximos são retornados.

## Tecnologias

- Python 3
- pandas, NumPy
- scikit-learn (`CountVectorizer`, `cosine_similarity`)
- NLTK (`PorterStemmer`)

## Dataset

Os seguintes arquivos devem estar na pasta `datasets/`:
- `dataset_filmes.csv`: colunas `movie_id`, `title`, `overview`, `genres`, `keywords`
- `dataset_elenco.csv`: colunas `title`, `cast`, `crew` (e, opcionalmente, `movie_id`)

Fonte: [TMDB Developer Docs](https://developer.themoviedb.org/docs).
Arquivos de dados grandes não são versionados no Git (veja o `.gitignore`). Baixe-os diretamente da fonte original.

## Como executar

```bash
git clone https://github.com/mspiperno/movie-recommender.git
cd movie-recommender
pip install -r requirements.txt
python src/recommender.py
```

Digite o título de um filme em inglês e o programa mostrará 5 recomendações.

O código está em `src/recommender.py`. Se você quiser acompanhar o passo a passo de forma interativa.

## Limitações

- A busca exige o título exato (sem diferenciar maiúsculas de minúsculas) e em inglês.
- As recomendações são baseadas apenas em conteúdo; as avaliações dos usuários não são usadas.
- Apenas os 5 primeiros atores de cada filme entram na comparação.

## Autora

**Marina Piperno**
· [LinkedIn](https://www.linkedin.com/in/marina-piperno-278771190/)
· [GitHub](https://github.com/mspiperno)
