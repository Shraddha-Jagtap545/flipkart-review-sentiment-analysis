# Flipkart Review Sentiment Analysis

Classifies Flipkart product reviews (headphones/earphones) as **positive** or **negative** using
TF-IDF features and Logistic Regression, with a small Streamlit app for live predictions.

## Demo
Add a screenshot or GIF of the app here: `reports/app_demo.png`

## Approach
1. **Labels:** rating ≥ 4 → positive (1), rating ≤ 3 → negative (0)
2. **Cleaning:** lowercase, remove the scraped "READ MORE" text and non-letters.
   Stop words are kept so negations like "not good" are preserved.
3. **De-duplication:** 9,976 → 7,217 reviews (the dataset contains many repeated reviews that would otherwise leak between train and test)
4. **Features:** TF-IDF, 5,000 features, unigrams + bigrams
5. **Model:** Logistic Regression with `class_weight="balanced"` (about 78% of reviews are positive)
6. **Evaluation:** stratified 80/20 split, vectorizer fit on the training set only

## Results (test set, 1,444 reviews)
| Metric | Score |
|---|---|
| Accuracy | 0.855 |
| Macro F1 | 0.808 |
| Negative-class F1 | 0.712 |
| Positive-class F1 | 0.903 |
| Always-predict-positive baseline accuracy | 0.781 |

Accuracy alone is misleading here because of class imbalance, so the negative-class F1 and
macro F1 are the numbers to watch.

![Confusion matrix](reports/confusion_matrix.png)
![Top words](reports/top_words.png)

## Run locally
```bash
pip install -r requirements.txt
python train.py          # trains the model, saves it to models/ and figures to reports/
streamlit run app.py
```

## Project structure
```
├── app.py            # Streamlit app
├── train.py          # data cleaning, training, evaluation, plots
├── utils.py          # text cleaning shared by train.py and app.py
├── data/flipkart_data.csv
├── models/           # created by train.py
├── reports/          # metrics and figures created by train.py
└── requirements.txt
```

## Limitations
- Bag-of-words models miss sarcasm and some negations (e.g. "not bad at all" is predicted negative).
- Rating 3 is treated as negative; a three-class (positive / neutral / negative) version would be a natural next step.
- The dataset covers one product category, so results may not transfer to other categories.

## Tech stack
Python, pandas, scikit-learn, matplotlib, seaborn, Streamlit
