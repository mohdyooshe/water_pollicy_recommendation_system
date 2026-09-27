# NLP-Based Policy Analysis and Recommendation System for State-wise Water Rationing

An end-to-end, evidence-based water rationing policy recommendation and topic modeling system powered by Indian state water policies, Latent Dirichlet Allocation (LDA), Sentence-Transformers (`all-MiniLM-L6-v2`), a Flask API backend, and a modern Vanilla HTML/CSS/JavaScript single-page frontend.

---

## 1. System Architecture

```text
Government Policy Documents (PDF / OCR)
                 │
                 ▼
     Preprocessing & Chunking (150 words, 30 overlap)
                 │
                 ▼
     Sentence-Transformer (all-MiniLM-L6-v2) & LDA (k=4)
                 │
                 ▼
    Precomputed Embedding Cache (cache_embeddings.npz, 1,076 chunks)
                 │
                 ▼
      Policy Recommendation Engine (State-aware, Severity-gated)
                 │
                 ▼
          Flask REST API (backend/app.py & backend/routes/api.py)
                 │
                 ▼
         Native fetch() API (frontend/js/api.js)
                 │
                 ▼
    Vanilla HTML5 + CSS3 Dashboard (frontend/index.html & css/style.css)
```

---

## 2. Directory Structure

```text
water_policy_nlp/
├── backend/
│   ├── app.py                     <- Flask Application entry point (CORS, static server, warm-up)
│   ├── routes/
│   │   ├── __init__.py            <- Blueprint package initialization
│   │   └── api.py                 <- REST API routes (/api/health, /api/states, /api/recommend)
│   ├── schemas.py                 <- Pydantic schemas for request validation & response formatting
│   ├── services/
│   │   ├── __init__.py
│   │   └── recommendation_service.py <- Singleton service wrapping the NLP engine
│   └── test_flask_api.py          <- Comprehensive automated Flask test suite
│
├── frontend/
│   ├── index.html                 <- Accessible semantic HTML5 single-page application
│   ├── css/
│   │   └── style.css              <- Vanilla CSS design system (exact Tailwind matching)
│   ├── js/
│   │   ├── api.js                 <- Native ES6 fetch() API communication client
│   │   └── app.js                 <- Client state, event listeners, dynamic DOM rendering
│   └── README.md                  <- Frontend documentation
│
├── src/                           <- Core AI / NLP Pipeline
│   ├── bert_embeddings.py         <- Sentence-Transformer (all-MiniLM-L6-v2) & chunking
│   ├── similarity.py              <- Vector cosine similarity calculation & search
│   ├── lda_model.py               <- LDA topic modeling with UMass topic coherence
│   ├── recommendation_engine.py   <- Severity gating, multi-criteria composite scoring & evidence
│   ├── preprocessing.py           <- Tokenizer & stopwords filtering with water safeguards
│   ├── text_cleaner.py            <- Conservative text cleaner
│   ├── document_loader.py         <- PyMuPDF text stream extraction & OCR router
│   ├── ocr.py                     <- Tesseract OCR integration
│   ├── run_pipeline.py            <- End-to-end pipeline execution script
│   ├── run_recommendation.py      <- CLI recommendation execution script
│   └── visualizer.py              <- Topic distribution & coherence charts
│
├── data/                          <- Historical Policy PDFs, extracted text & cache files
│   ├── cache_chunks.json          <- 1,076 indexed passage chunks metadata
│   ├── cache_embeddings.npz       <- Dense 384-dimensional vector embeddings cache
│   ├── cleaned/                   <- Cleaned policy text files
│   ├── extracted/                 <- Raw extracted text files
│   └── *.pdf                      <- Source state policy enactments
│
├── notebooks/                     <- Jupyter notebooks & research figures
├── reports/                       <- Recommendation engine validation reports
├── config.py                      <- Hyperparameters, filepaths & preserved vocabulary
├── requirements.txt               <- Python dependencies (Flask, Sentence-Transformers, etc.)
└── README.md                      <- Project documentation
```

---

## 3. Installation & Setup

### Step 1: Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: OCR Configuration (Optional for Scanned PDFs)
For scanned PDFs, ensure Tesseract OCR is installed. Digital PDFs extract text natively via PyMuPDF without OCR.

---

## 4. Running the Project

### Start the Flask Server
Run:
```bash
python backend/app.py
```
This loads the Sentence-Transformer model and precomputed embedding cache into RAM on startup and serves both the REST API and the frontend dashboard at:
```
http://127.0.0.1:5000/
```

### Open the Application
Open any web browser and visit:
```
http://127.0.0.1:5000/
```

---

## 5. Running the Test Suite

Run the Flask API test suite anytime:
```bash
python backend/test_flask_api.py
```
This verifies:
1. `GET /api/health` returns status `200` and `ok`.
2. `GET /api/states` dynamically retrieves indexed states from corpus.
3. `POST /api/recommend` returns severity-appropriate measures and documentary evidence.
4. Baseline scenario returns `NORMAL_CONDITIONS` when water storage is adequate.
5. Invalid parameters correctly return `HTTP 422 Unprocessable Entity`.
