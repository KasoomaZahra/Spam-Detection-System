# SMS / Email Spam Detection System

Production-ready spam classification using classical NLP + ML, with optional DistilBERT fine-tuning and deployable Streamlit / FastAPI interfaces.

## Features

| Component | Details |
|-----------|---------|
| **Dataset** | UCI SMS Spam Collection (`text`, `label`: spam/ham) |
| **NLP** | Lowercase, clean, tokenize, stopwords, **lemmatization** |
| **Features** | **TF-IDF** (primary), CountVectorizer comparison |
| **Models** | Logistic Regression (tuned), Multinomial NB, Linear SVM |
| **Evaluation** | Accuracy, Precision, Recall, F1, confusion matrix, ROC |
| **Bonus** | GridSearchCV, 5-fold CV, `joblib` save/load |
| **Deploy** | Streamlit UI + FastAPI `/predict` |

## Quick Start

```bash
cd "Spam Detection System"
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python train.py
```

### Streamlit app

```bash
streamlit run app_streamlit.py
```

### FastAPI

```bash
uvicorn api_fastapi:app --reload
# POST http://127.0.0.1:8000/predict  {"text": "WIN a free prize!"}
```

### Optional BERT

```bash
pip install torch transformers datasets accelerate
python optional_bert.py
```

## Project Structure

```
├── config.py              # Paths and constants
├── train.py               # End-to-end training pipeline
├── app_streamlit.py       # Web UI
├── api_fastapi.py         # REST API
├── optional_bert.py       # DistilBERT fine-tuning
├── src/
│   ├── data_loader.py     # Download/load SMS dataset
│   ├── preprocessing.py   # NLP pipeline
│   ├── features.py        # TF-IDF / Count vectorizers
│   ├── models.py          # Model configs + GridSearch
│   ├── evaluation.py      # Metrics + CV
│   ├── visualization.py   # Plots
│   └── predict.py         # predict_message()
├── data/                  # Dataset (auto-downloaded)
├── models/                # Saved joblib artifacts
└── artifacts/             # CSV metrics + PNG plots
```

## `predict_message(text)`

```python
from src.predict import predict_message

result = predict_message("Congratulations! You won $1000!")
# {'label': 'Spam', 'raw_label': 'spam', 'confidence': 0.94, ...}
```

## Model Selection

After training, see `artifacts/model_comparison.csv` and console output. **Logistic Regression (tuned)** is usually the best balance of F1, interpretability, and inference speed. Naive Bayes is fast and strong on sparse text; SVM can match LR but lacks native probabilities.

## Outputs

- `artifacts/model_comparison.csv` — metric table
- `artifacts/confusion_matrix_best.png`
- `artifacts/class_distribution.png`
- `artifacts/roc_curves.png`
- `models/best_model.joblib`, `tfidf_vectorizer.joblib`, `preprocessor.joblib`

## License

Educational / portfolio use. SMS Spam Collection dataset: public UCI repository.
