"""The candidate models, and prediction with word-level explanations."""
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

from .data import normalise


def words():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def chars():
    # Roman Urdu has no fixed spelling (nahi / nhi / nahin), so pieces of words
    # carry over between spellings where whole words do not.
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                           max_features=150_000, sublinear_tf=True)


def candidates():
    """Name -> untrained model. `class_weight="balanced"` stops rare emotions being ignored."""
    return {
        "Always neutral (baseline)": DummyClassifier(strategy="most_frequent"),
        "Naive Bayes, words": make_pipeline(words(), ComplementNB()),
        "Linear SVM, words": make_pipeline(words(), LinearSVC()),
        "Linear SVM, words, balanced": make_pipeline(
            words(), LinearSVC(class_weight="balanced", C=0.2)),
        "Linear SVM, words + characters, balanced": make_pipeline(
            make_union(words(), chars()), LinearSVC(class_weight="balanced", C=0.1)),
        "Logistic regression, words + characters, balanced": make_pipeline(
            make_union(words(), chars()),
            LogisticRegression(class_weight="balanced", C=2, max_iter=300)),
    }


def predict(model, text: str) -> dict:
    """Return the top emotion, every probability, and how much each word mattered.

    A word's effect is measured, not guessed: the word is removed, the model is
    run again, and the change in the top emotion's probability is reported.
    """
    tokens = normalise(text).split()
    if not tokens:
        raise ValueError("Text is empty")
    # One batch: the full text first, then the text with each word left out.
    variants = [" ".join(tokens)]
    variants += [" ".join(tokens[:i] + tokens[i + 1:]) for i in range(len(tokens))]
    probs = model.predict_proba(variants)
    top = int(probs[0].argmax())
    # classes_ comes from the trained model itself, so a score can never be
    # attached to the wrong emotion.
    classes = [str(c) for c in model.classes_]
    return {
        "emotion": classes[top],
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs[0])},
        "words": [{"word": w, "effect": round(float(probs[0][top] - p[top]), 4)}
                  for w, p in zip(tokens, probs[1:])],
    }
