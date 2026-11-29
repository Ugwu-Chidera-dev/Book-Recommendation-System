# Book Recommendation System

A beginner-friendly, content-based book recommendation system built with Python,
Pandas and Scikit-learn. It uses real book metadata from the Book-Crossing dataset
and recommends books with similar titles, authors and publishers.

## 1. How it works

This project uses two techniques:

1. **TF-IDF (Term Frequency–Inverse Document Frequency):** converts each book's
   descriptive text into a numerical vector. Words that help distinguish one
   book from another receive more weight.
2. **Cosine distance / nearest neighbors:** compares the vectors and finds the
   books closest to the selected book. The displayed similarity is `1 - cosine
   distance`.

The system is content-based. It does not learn from a reader's personal history
or predict ratings. It recommends books whose available metadata is similar.

## 2. Dataset

Recommended source: [Kaggle - Book Recommendation Dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)

Original dataset information: [GroupLens - Book-Crossing](https://grouplens.org/datasets/book-crossing/)

The original Book-Crossing collection contains approximately 271,379 books,
278,858 users and 1,149,780 ratings. It was collected in August and September
2004. The project uses the book metadata file only; user and rating files are
not required.

### Download and place the data

1. Download the dataset from Kaggle (a Kaggle account may be required).
2. Extract the downloaded archive.
3. Find `Books.csv` (some copies may call it `BX-Books.csv`).
4. Place that file directly inside this project's `data/` folder.

Expected layout:

```text
book_recommendation_system/
├── data/
│   ├── Books.csv
│   └── .gitkeep
├── book_recommender.py
├── requirements.txt
└── README.md
```

Do not upload the full dataset to GitHub unless you have checked the dataset's
terms and have a reason to redistribute it. The original dataset should be
properly acknowledged when used in research or public work.

## 3. Requirements

- Python 3.10 or newer
- pip
- The books CSV file described above

## 4. Installation

Open a terminal in the project directory.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Run the program

```bash
python book_recommender.py
```

When the model is ready, enter a book title, for example:

```text
Enter a book title (or type 'exit' to quit): Harry Potter and the Sorcerer's Stone
```

The system displays up to five similar books, their authors, publishers and
similarity scores. Type `exit` to close the program.

The example title is illustrative; the exact match depends on the dataset copy.

## 6. Understanding the code, step by step

### Step 1 - Imports and paths

- `pathlib.Path` locates the dataset relative to the Python file.
- `pandas` reads and cleans the CSV.
- `TfidfVectorizer` converts text into numerical features.
- `NearestNeighbors` finds books with similar feature vectors.

### Step 2 - Load the data

`load_books()` searches for `Books.csv` or `BX-Books.csv`, reads the CSV and
standardizes common column names. It accepts the comma-delimited Kaggle format
and the semicolon-delimited original Book-Crossing format.

It keeps the title and author, uses publisher when available, removes records
without titles and removes duplicate records.

### Step 3 - Prepare features

`prepare_features()` combines a book's title, author and publisher into one
text field. The author is repeated to give it slightly more influence in the
TF-IDF representation.

This is a simple feature-engineering decision, not a learned weighting model.

### Step 4 - Convert text with TF-IDF

`train_recommender()` fits the TF-IDF vectorizer on the book descriptions.
The result is a sparse matrix: most books contain only a small fraction of
the words in the entire vocabulary, so storing only non-zero values saves memory.

`min_df=2` ignores terms that occur in only one book. `ngram_range=(1, 2)`
allows both individual words and two-word phrases to be considered.

### Step 5 - Fit nearest neighbors

The nearest-neighbor model is fitted to the TF-IDF matrix using cosine distance.
This step builds the searchable index; it does not train a neural network or a
supervised predictive model.

### Step 6 - Find the selected book

`find_book()` first looks for an exact title match. If it cannot find one, it
tries a partial title match.

### Step 7 - Generate recommendations

`recommend_books()` gets the selected book's vector, searches for its nearest
neighbors, excludes the selected book itself and returns the closest results.

The similarity displayed is:

```python
similarity = 1 - cosine_distance
```

A higher value means the book metadata vectors are closer. It is not a
probability that the reader will enjoy the book.

### Step 8 - Run the interactive program

`main()` loads the data and builds the model once. It then accepts multiple
book-title searches without rebuilding the model each time.

## 7. Project limitations

- The dataset is historical (2004), not a live book catalogue.
- The metadata does not provide rich descriptions or reliable genre labels.
- Similar authors or publishers can influence results even when the books'
  stories are different.
- The model does not personalize recommendations to an individual reader.
- Similarity is a text-feature comparison, not a measure of reading enjoyment.

## 8. Possible improvements

After understanding and testing this version, consider:

1. Add a Streamlit interface.
2. Use book ratings to build an item-based collaborative filtering model.
3. Combine content-based and collaborative recommendations into a hybrid system.
4. Add evaluation using a train/test split and ranking metrics such as Precision@K
   or Recall@K.
5. Add richer book descriptions or genre information from a properly licensed
   source.

## 9. Dataset acknowledgement

The Book-Crossing dataset was collected by Cai-Nicolas Ziegler in August and
September 2004. For academic use, acknowledge the dataset and consult its
original documentation and usage conditions.

Suggested research citation:

Cai-Nicolas Ziegler, Sean M. McNee, Joseph A. Konstan, and Georg Lausen.
"Improving Recommendation Lists Through Topic Diversification."
Proceedings of the 14th International World Wide Web Conference (WWW '05), 2005.

Dataset documentation: https://grouplens.org/datasets/book-crossing/
