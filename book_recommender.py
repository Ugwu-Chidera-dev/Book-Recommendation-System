"""
Content-based Book Recommendation System.

Run:
    python book_recommender.py

The program expects a Book-Crossing/Kaggle books CSV in the data/ folder.
Supported filenames include Books.csv and BX-Books.csv.
"""

from pathlib import Path
import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
POSSIBLE_FILES = [
    DATA_DIR / "Books.csv",
    DATA_DIR / "BX-Books.csv",
    DATA_DIR / "books.csv",
    DATA_DIR / "BX-Books.csv",
]


def normalize_column_name(column_name):
    """Make different dataset column naming styles consistent."""
    name = str(column_name).strip().lower().replace("\ufeff", "")
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def load_books():
    """Load the books CSV and standardize the columns we need."""
    csv_path = next((path for path in POSSIBLE_FILES if path.exists()), None)

    if csv_path is None:
        raise FileNotFoundError(
            "Books dataset not found. Put Books.csv or BX-Books.csv "
            "inside the project's data/ folder. See README.md."
        )

    # The original Book-Crossing dump uses semicolons; Kaggle mirrors
    # commonly use commas. sep=None lets pandas detect the delimiter.
    books = pd.read_csv(
        csv_path,
        sep=None,
        engine="python",
        encoding="latin-1",
        on_bad_lines="skip",
    )

    books.columns = [normalize_column_name(column) for column in books.columns]

    # Accept common column names used by the original and Kaggle datasets.
    aliases = {
        "title": ["book-title", "title"],
        "author": ["book-author", "author"],
        "publisher": ["publisher"],
        "isbn": ["isbn"],
        "year": ["year-of-publication", "year"],
    }

    selected = {}
    for standard_name, possible_names in aliases.items():
        for candidate in possible_names:
            if candidate in books.columns:
                selected[standard_name] = candidate
                break

    if "title" not in selected or "author" not in selected:
        raise ValueError(
            "The CSV must contain book title and author columns. "
            f"Columns found: {list(books.columns)}"
        )

    result = pd.DataFrame()
    for standard_name, source_name in selected.items():
        result[standard_name] = books[source_name]

    if "publisher" not in result:
        result["publisher"] = ""

    result["title"] = result["title"].fillna("").astype(str).str.strip()
    result["author"] = result["author"].fillna("").astype(str).str.strip()
    result["publisher"] = result["publisher"].fillna("").astype(str).str.strip()

    # Remove rows without a useful title and remove exact duplicate ISBNs
    # where possible. If ISBN is absent, remove duplicate title/author pairs.
    result = result[result["title"] != ""].copy()

    if "isbn" in result.columns:
        result = result.drop_duplicates(subset="isbn", keep="first")
    else:
        result = result.drop_duplicates(subset=["title", "author"], keep="first")

    result = result.reset_index(drop=True)

    if len(result) < 2:
        raise ValueError("At least two valid books are required.")

    return result


def prepare_features(books):
    """Combine book metadata into text for TF-IDF."""
    # Repeating the author gives author matches slightly more influence.
    books = books.copy()
    books["features"] = (
        books["title"] + " " +
        books["author"] + " " + books["author"] + " " +
        books["publisher"]
    )
    return books


def train_recommender(books):
    """
    Learn the TF-IDF representation and fit a nearest-neighbor index.

    This is not supervised learning: there are no labels or target values.
    """
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
    )

    feature_matrix = vectorizer.fit_transform(books["features"])

    if feature_matrix.shape[1] == 0:
        raise ValueError(
            "No useful text features were found. Check the dataset columns."
        )

    model = NearestNeighbors(metric="cosine", algorithm="brute")
    model.fit(feature_matrix)

    return vectorizer, feature_matrix, model


def find_book(books, title):
    """Find an exact title match, or return partial title matches."""
    search_title = title.strip().casefold()

    exact_matches = books[
        books["title"].str.casefold() == search_title
    ]

    if not exact_matches.empty:
        return exact_matches

    partial_matches = books[
        books["title"].str.casefold().str.contains(
            re.escape(search_title), na=False
        )
    ]
    return partial_matches


def recommend_books(
    title,
    books,
    vectorizer,
    feature_matrix,
    model,
    number_of_recommendations=5,
):
    """Return the most similar books for a selected title."""
    matches = find_book(books, title)

    if matches.empty:
        return None, pd.DataFrame()

    # If multiple editions or records share a title, use the first match.
    selected_index = int(matches.index[0])
    selected_vector = feature_matrix[selected_index]

    number_to_find = min(
        number_of_recommendations + 1,
        len(books),
    )

    distances, indices = model.kneighbors(
        selected_vector,
        n_neighbors=number_to_find,
    )

    recommendations = []
    for distance, book_index in zip(distances[0], indices[0]):
        if book_index == selected_index:
            continue

        book = books.iloc[book_index]
        recommendations.append({
            "title": book["title"],
            "author": book["author"],
            "publisher": book["publisher"],
            "similarity": round(float(1 - distance), 3),
        })

        if len(recommendations) == number_of_recommendations:
            break

    selected_book = books.iloc[selected_index]
    return selected_book, pd.DataFrame(recommendations)


def main():
    print("\n======================================")
    print("       BOOK RECOMMENDATION SYSTEM")
    print("======================================\n")

    try:
        print("Loading book dataset...")
        books = load_books()
        print(f"Loaded {len(books):,} books.")

        print("Preparing book information...")
        books = prepare_features(books)

        print("Building the recommendation model...")
        vectorizer, feature_matrix, model = train_recommender(books)

        print("The recommendation system is ready!\n")

        while True:
            title = input(
                "Enter a book title (or type 'exit' to quit): "
            ).strip()

            if title.casefold() in {"exit", "quit"}:
                print("Thank you for using the Book Recommendation System.")
                break

            if not title:
                print("Please enter a book title.\n")
                continue

            selected_book, results = recommend_books(
                title,
                books,
                vectorizer,
                feature_matrix,
                model,
            )

            if selected_book is None:
                print("No matching book was found. Try another title.\n")
                continue

            print(f"\nRecommendations based on: {selected_book['title']}")
            print(f"Author: {selected_book['author']}\n")

            if results.empty:
                print("No similar books could be found.\n")
                continue

            for position, book in enumerate(results.itertuples(), start=1):
                print(f"{position}. {book.title}")
                print(f"   Author: {book.author}")
                print(f"   Publisher: {book.publisher}")
                print(f"   Similarity: {book.similarity:.3f}\n")

    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"\nError: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
