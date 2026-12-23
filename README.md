# Roman Urdu emotion detection

[![tests](https://github.com/iamsudaiskhan/roman-urdu-emotion/actions/workflows/tests.yml/badge.svg)](https://github.com/iamsudaiskhan/roman-urdu-emotion/actions/workflows/tests.yml)

Finds the main emotion in a comment written in Roman Urdu or mixed Urdu and English: **angry, fear, happy, neutral, sad or surprise**. It also shows which words led to the answer.

![The demo page](docs/demo.png)

## Results

Trained on 15,482 comments and tested once on 3,871 comments the model had never seen.

| | Macro F1 | Accuracy |
|---|---|---|
| **Linear SVM, words + characters, balanced** | **0.485** | **69.6%** |
| Logistic regression, same features (used in the demo) | 0.479 | 68.2% |

58% of the comments are neutral, so always answering "neutral" would already give 58% accuracy. That is why macro F1, which counts all six emotions equally, is the main score.

| Emotion | Test comments | F1 (best model) |
|---|---|---|
| neutral | 2,260 | 0.77 |
| happy | 719 | 0.67 |
| angry | 666 | 0.60 |
| sad | 135 | 0.31 |
| fear | 46 | 0.28 |
| surprise | 45 | 0.28 |

Six models were compared with 5-fold cross-validation on the training part only:

| Model | Macro F1 | Accuracy |
|---|---|---|
| Always neutral (baseline) | 0.123 | 58.4% |
| Naive Bayes, words | 0.363 | 66.5% |
| Linear SVM, words | 0.398 | 68.0% |
| Linear SVM, words, balanced | 0.445 | 66.9% |
| Logistic regression, words + characters, balanced | 0.460 | 67.0% |
| Linear SVM, words + characters, balanced | 0.460 | 68.7% |

Every number, with the confusion matrices, is in [`docs/results.json`](docs/results.json).

**What helped**

- **Class weights.** Without them the rare emotions were mostly ignored.
- **Pieces of words.** Roman Urdu has no fixed spelling (`nahi`, `nhi`, `nahin`), and character n-grams still match when the spelling changes.

## Run it

```bash
pip install -r requirements.txt
python -m emotion.train examples/sample.csv --folds 2
uvicorn emotion.app:app
```

Open http://localhost:8000. The sample file has only 60 short sentences written for this repo, so it shows that the code works, not how good the model is. For a useful model, train on your own CSV with `text` and `label` columns:

```bash
python -m emotion.train path/to/data.csv
```

Run the tests with `python -m pytest`.

## How it works

1. **Clean first.** Repeated comments are kept once, and comments that appear with two different labels are dropped (20,149 rows become 19,353). This happens before the split, so no comment is in both training and test data.
2. **Turn text into numbers.** TF-IDF over words, word pairs, and pieces of 2 to 5 characters.
3. **Compare, then test once.** Models are chosen on the training part. The test part is used only at the end.
4. **Explain.** For each word, the demo removes it, runs the model again, and shows how much the probability changed.

## Limits

- It is weak on sadness, fear and surprise, which have few examples.
- It gives one emotion per comment and does not detect sarcasm.
- Almost all the training text is in Latin letters, so do not expect it to work on Urdu script.
- It labels the tone of a comment. It says nothing about a person's mental state and must not be used for that.

## Data

The dataset is not included because we could not confirm its licence. Its labels and size are close to the RU-EN-Emotion corpus described in [Emotion Detection in Code-Mixed Roman Urdu - English Text](https://dl.acm.org/doi/10.1145/3552515), but we have not confirmed that it is the same data.

## Credits

Started as a group project for Introduction to NLP at Forman Christian College, taught by Dr. Faizad Ullah, by **Sudais Khan, Huzaifa and Hamayal**.

This repo is a rebuilt version. The first version matched the model's scores to the wrong emotion names and had features that were only placeholders. Here that bug is fixed and covered by a test, the placeholders are gone, and the model was tested again from scratch.
