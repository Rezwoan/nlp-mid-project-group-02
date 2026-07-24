# Emotion Detection — NLP Mid-Term Project (Group 02)

Natural Language Processing (Section A) · Summer 2025-2026
American International University-Bangladesh (AIUB)

Multi-class **emotion detection** from text. We apply the same NLP pipeline to two
different emotion datasets and compare three classifiers — Naive Bayes, Logistic
Regression and Support Vector Machine — over two text representations (Bag of Words
and TF-IDF).

## Group members

| Name | ID |
|------|----|
| Md Rafit Rahad | 23-52476-2 |
| Din Muhammad Rezwoan | 23-51712-2 |
| Kazi Ayesha Afia Rayeesa | 23-52794-2 |
| Atkiya Anisa Latifi | 23-52506-2 |

## Datasets

| # | Dataset | Rows (after cleaning) | Classes |
|---|---------|----------------------|---------|
| 1 | [Synthetic Emotions (14K Texts, 7 Emotions)](https://www.kaggle.com/datasets/prashanthan24/synthetic-emotions-dataset-14k-texts-7-emotions) | 13,967 | Anger, Sad, Fun, Hate, Happiness, Love, Surprise |
| 2 | [Emotions in Text](https://www.kaggle.com/datasets/ishantjuyal/emotions-in-text) | 21,456 | happy, sadness, anger, fear, love, surprise |

## Pipeline

The same steps are applied to both datasets:

1. **Tokenization** — NLTK `word_tokenize`
2. **Case folding** — lowercase every token
3. **Synonym substitution** — expand apostrophe-stripped shorthand (`dont` → `do not`, `im` → `i am`)
4. **Lemmatization** — spaCy `en_core_web_sm` (chosen over stemming so features stay real words)
5. **Vectorization** — `CountVectorizer` (Bag of Words) and `TfidfVectorizer` (TF-IDF), both with
   `stop_words='english'` (stop-word and punctuation removal happen here, fit on the training set only)
6. **Classification** — `MultinomialNB`, `LogisticRegression`, `LinearSVC` (all default settings)

Evaluation uses accuracy and a per-class classification report, plus a confusion matrix for the
best combination of each dataset.

## Results (test accuracy)

| Algorithm | Representation | Dataset 1 | Dataset 2 |
|-----------|----------------|-----------|-----------|
| Naive Bayes | BoW | 0.9821 | 0.7754 |
| Naive Bayes | TF-IDF | 0.9817 | 0.6869 |
| Logistic Regression | BoW | 0.9885 | 0.8674 |
| Logistic Regression | TF-IDF | 0.9878 | 0.8472 |
| Support Vector Machine | BoW | 0.9878 | 0.8649 |
| **Support Vector Machine** | **TF-IDF** | **0.9896** | **0.8777** |

Best combination on **both** datasets: **Support Vector Machine + TF-IDF**.

## Repository structure

```
nlp_mid_project_group_02/
├── nlp_mid_project_group_02.ipynb      # the notebook (executed, with outputs, no comments)
├── report/
│   ├── nlp_mid_project_group_02.pdf     # project report
│   └── nlp_mid_project_group_02.docx    # editable report
├── Data/
│   ├── Synthetic_Emotions_14K/synthetic_emotions.csv
│   └── Emotions_in_Text/Emotion_final.csv
├── samples/                             # first 100 rows of each original dataset
│   ├── sample_synthetic_emotions_100.csv
│   └── sample_emotions_in_text_100.csv
└── README.md
```

## How to run

The notebook is configured to run on **Kaggle**. Create a new Kaggle notebook, add both datasets
as inputs (the two links above), and run all cells — it reads them from `/kaggle/input/...` and
`nltk.download('punkt_tab')` runs inside the notebook. spaCy's `en_core_web_sm` is available on
Kaggle by default.

The raw CSVs are also included under `Data/` for reference. To run it locally instead, install the
libraries below and change the two `pd.read_csv(...)` paths to the matching files under `Data/`:

```bash
pip install pandas nltk spacy scikit-learn matplotlib
python -m spacy download en_core_web_sm
```

## Libraries

nltk · spaCy · scikit-learn · pandas · matplotlib (no other external libraries)
