# SMS Spam Classification

Classifying SMS messages as **spam** or **ham** (not spam). The project implements **Naive Bayes from scratch** (without `sklearn.naive_bayes`) and compares it with Logistic Regression and a small Neural Network.

> Individual lab project for a Machine Learning course.

## Results

Evaluated on a held-out test set of 1,115 messages. Precision, recall and F1 are for the **spam** class.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes (from scratch) | 97.94% | 95.65% | 88.59% | 91.99% |
| CountVectorizer + Logistic Regression | 98.48% | 100.00% | 88.59% | 93.95% |
| TF-IDF + Logistic Regression | 96.77% | 100.00% | 75.84% | 86.26% |
| Neural Network (Dense + TF-IDF) | 97.76% | 95.59% | 87.25% | 91.23% |

<p align="center">
  <img src="results/confusion_matrix_nb.png" width="320" alt="Confusion matrix of Naive Bayes">
  <img src="results/label_distribution.png" width="380" alt="Label distribution">
</p>

<p align="center">
  <img src="results/nn_training_curves.png" width="650" alt="Neural network training curves">
</p>

## Dataset

- **SMS Spam Collection** (UCI Machine Learning Repository): 5,572 messages, of which 4,825 are ham and 747 are spam.
- The classes are imbalanced (about 6.5 : 1), so the train/test split (80/20, `random_state=42`) is **stratified**.
- Train set: 4,457 messages. Test set: 1,115 messages.

## Method

1. **Preprocessing** (NLTK): lowercase, remove URLs, numbers and punctuation, tokenize, remove stopwords, lemmatize.
2. **Naive Bayes from scratch**: multinomial model built with `collections.Counter`, Laplace smoothing, and log-probabilities to avoid underflow.
3. **Baselines**: Logistic Regression on CountVectorizer and on TF-IDF features.
4. **Neural Network** (Keras): Dense(64) → Dropout(0.3) → Dense(16) → Dense(1, sigmoid) on TF-IDF vectors, trained for 8 epochs.
5. **Extra experiments**: effect of the class prior (uniform 0.5/0.5 instead of the empirical prior) and of `class_weight="balanced"`.

## Key findings

- **Simple models are enough here.** The Neural Network did not beat Naive Bayes or Logistic Regression (F1 91.2% vs 92.0% and 94.0%), and its training curves show signs of overfitting on a dataset of only ~5.5k messages.
- **Naive Bayes errors:** 23 of 1,115 test messages were misclassified: 17 spam messages missed (false negatives) and 6 ham messages flagged as spam (false positives). Missed spam tends to be very short or written with abbreviations.
- **Precision vs recall trade-off.** TF-IDF + Logistic Regression has perfect precision but low recall (75.8%). With `class_weight="balanced"`, recall rises to 90.6% while precision drops to 90.6%.
- **Class prior matters.** Using a uniform prior in Naive Bayes raises spam recall (88.6% to 91.3%) but lowers precision a lot (95.7% to 76.0%), because ham messages become easier to flag as spam.

## Project structure

```
sms-spam-classification/
├── data/                # SMS Spam Collection (tab-separated)
├── notebooks/           # NaiveBayes_SMSSpam.ipynb
├── results/             # figures used in this README
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/nguyenthithanhhue-13/sms-spam-classification.git
cd sms-spam-classification
pip install -r requirements.txt
cd notebooks
jupyter notebook NaiveBayes_SMSSpam.ipynb
```

Run the notebook from the `notebooks/` folder so the relative path to `data/` works. NLTK resources are downloaded automatically by the notebook.

## Tech stack

Python, pandas, NumPy, NLTK, scikit-learn, TensorFlow/Keras, Matplotlib

## Limitations and future work

- Numbers are removed during preprocessing, although phone numbers and prices are strong spam signals. Keeping them (or replacing them with a special token) is a natural next step.
- Results come from a single train/test split. Cross-validation would give more reliable estimates.
- Try decision-threshold tuning, character n-grams, and pre-trained embeddings or Transformer models.

## Data source

SMS Spam Collection, UCI Machine Learning Repository.
