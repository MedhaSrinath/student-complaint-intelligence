# Student Complaint Intelligence System

An NLP-based system that analyzes student complaints and automatically classifies them by department, sentiment, and priority using text-processing and machine-learning techniques. The system also extracts important information and identifies similar or recurring complaints using semantic similarity, helping administrators prioritize issues and resolve student concerns more efficiently.

## Problem Statement

Universities receive a large number of student complaints related to academics, hostel facilities, transportation, food, infrastructure, internet services, finance, and other campus services. Since these complaints are usually written in unstructured natural language, manually reading, categorizing, prioritizing, and identifying recurring issues can be time-consuming and inconsistent.

This project aims to develop an NLP-based system that can automatically understand student complaints, classify their category, analyze sentiment, determine priority, extract relevant information, and identify similar or recurring complaints. The system is designed to help administrators better understand common student issues and prioritize complaints that require immediate attention.

## Key Features

- **Complaint Classification**  
  Automatically categorizes complaints by department. Lift or elevator fault and repair reports are routed to Maintenance, while other complaints use the trained department classifier.

- **Sentiment Analysis**  
  Identifies whether the expressed sentiment in a complaint is Positive, Neutral, or Negative.

- **Priority Detection**  
  Estimates the urgency of a complaint and classifies it into levels such as Low, Medium, High, or Critical.

- **Key Information Extraction**  
  Extracts useful information such as locations, dates, departments, and other relevant entities from complaint text.

- **Duration Extraction**
  Identifies common time spans and start-time phrases, such as “for three days” or “since Monday,” in the extracted complaint entities.

- **Similar Complaint Detection**  
  Uses semantic similarity to identify complaints that describe the same or similar issue even when different words are used.

- **Live Duplicate Suggestions**  
  Before a new complaint is submitted, TF-IDF compares it with previously submitted complaints and suggests likely matches. Students can review the existing complaint and its status before deciding whether to submit anyway. The current 20% similarity cutoff is provisional and can be evaluated with `python scripts/evaluate_duplicate_detection.py`.

- **Recurring Complaint Groups**
  Groups similar submitted complaints using TF-IDF, labels each group with its most relevant terms, and shows the number of related reports to help admins spot possible recurring issues.

- **+1 Existing Issue**
  Students can endorse an existing issue with +1. Each endorsement is counted as an additional report in dashboard and report totals, while the original submission date is preserved.

- **Recurring Issue Identification**  
  Groups similar complaints to help administrators identify problems affecting multiple students.

- **Priority Escalation**  
  Repeated reports of the same issue can be used to identify recurring high-impact problems and support escalation.

- **Resolution Suggestions** *(Planned / Optional)*  
  Based on previously handled complaints, the system may suggest basic possible resolutions for common issues.

- **Emotion Detection**
  Uses a small, explainable set of wording cues to identify Anger, Frustration, Sadness, or Fear. It shows the matched words and returns Neutral when no clear cue is found; this is a lightweight heuristic, not a trained emotion model.

## Example

### Input

> "The Wi-Fi in Block C has not been working for three days and nobody has responded to our complaints. This is extremely frustrating."

### Expected Analysis

```text
Category: IT / Internet
Sentiment: Negative
Emotion: Frustration
Priority: High

Location: Block C
Duration: 3 days

Similar Complaints: 12
Recurring Issue: Block C Wi-Fi
```

## Setup

1. Create and activate a virtual environment (recommended), then install dependencies from the repository root:

   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** `scikit-learn` must match the pinned version (`1.7.0`) so the saved `.pkl` models load properly.

2. Optional — download the spaCy English model for enhanced entity extraction:

   ```bash
   python -m spacy download en_core_web_sm
   ```

3. **Storage:** CampusPulse uses **SQLite only** (`complaint_database.py` / `campuspulse.db`), not Firebase. The database is initialized automatically at runtime.

4. **Secrets configuration (`.streamlit/secrets.toml`):** Create `.streamlit/secrets.toml` with your own credentials and department routing emails (do not commit this file):

   ```toml
   [general]
   sender_email = "your-sender-email@example.com"
   app_password = "your-app-password"

   [departments]
   Academics = "academics-dept@example.com"
   Administration = "administration-dept@example.com"
   "Fees / Finance" = "finance-dept@example.com"
   Hostels = "hostels-dept@example.com"
   "IT Support" = "it-support-dept@example.com"
   Maintenance = "maintenance-dept@example.com"
   "Security / Discipline" = "security-dept@example.com"
   Transport = "transport-dept@example.com"

   [admin]
   password = "choose-a-strong-password"
   ```

## Run

Run the Streamlit app from the repository root (all internal paths are relative to the root):

```bash
streamlit run app.py
```

## Folder Structure

```text
student-complaint-intelligence/
├── app.py                      # Streamlit web application
├── nlp_pipeline.py             # Core NLP classification, sentiment, priority, and similarity
├── complaint_database.py       # SQLite database persistence
├── department_routing.py       # Department routing & email lookup from secrets
├── email_utils.py              # Email notification helpers
├── duplicate_detection.py      # TF-IDF duplicate & recurring group detection
├── duration_extraction.py      # Duration / time-span extraction
├── emotion_detection.py        # Heuristic emotion detection
├── entity_extraction.py        # Entity extraction (optional spaCy support)
├── dataset/                    # Complaint datasets
├── data/                       # Additional data files
├── models/                     # Saved ML models (.pkl)
├── experiments/                # Experiment artifacts (includes runtime logreg_model.pkl)
├── scripts/                    # Dataset analysis, evaluation, DB inspection, and training scripts
└── tests/                      # Unit tests (run with: python -m pytest tests -q)
```

> **Datasets note:** Raw datasets are not stored in the repository. `data/processed/` holds the cleaned versions used by the experiments (see `data/processed/DATASET_MANIFEST.md` for the original dataset sources). To re-run `scripts/clean_and_prepare_datasets.py`, place the raw files in `data/raw/` locally first.

## NLP Techniques Used (Syllabus Mapping)

| Module | Topic | Technique / Method | Implementation File / Page |
| :--- | :--- | :--- | :--- |
| **Module 1: Foundations** | Tokenization, Normalization, Lemmatization | RegEx tokenization, spaCy lemmas, stop word removal | `nlp_pipeline.py`, `app.py` ("NLP Pipeline") |
| **Module 1: Foundations** | Minimum Edit Distance | Dynamic-programming Levenshtein distance & spelling suggestions | `edit_distance.py`, `app.py` ("NLP Pipeline" Stage 0) |
| **Module 2: Sequences & Syntax** | Part-of-Speech Tagging | Universal & fine-grained Penn Treebank POS tags via spaCy | `nlp_pipeline.py`, `app.py` ("NLP Pipeline" Stage 2) |
| **Module 2: Sequences & Syntax** | Information & Entity Extraction | Rule-based campus locations, duration extraction regex, spaCy NER | `entity_extraction.py`, `duration_extraction.py`, `app.py` |
| **Module 2: Sequences & Syntax** | N-gram Language Modeling | Bigram model with MLE, Laplace (Add-1), Add-k smoothing & perplexity | `ngram_lm.py`, `app.py` ("N-gram Analysis") |
| **Module 3: Vector Semantics** | TF-IDF Representations | TF-IDF sublinear word and character n-grams | `nlp_pipeline.py`, `duplicate_detection.py`, `app.py` |
| **Module 3: Vector Semantics** | Semantic Embeddings & Similarity | Sentence-BERT (`all-MiniLM-L6-v2`) dense vector cosine similarity | `nlp_pipeline.py`, `app.py` ("Submit Complaint" & "NLP Pipeline") |
| **Module 4: Transformers** | Transformer Inference | Pretrained RoBERTa sentiment classifier (`twitter-roberta-base-sentiment-latest`) | `nlp_pipeline.py`, `app.py` |
| **Module 5: Applications** | Text Classification & Emotion Analysis | Logistic Regression classifiers & keyword emotion detection | `nlp_pipeline.py`, `emotion_detection.py`, `department_routing.py` |

## Limitations and Future Work

- **Classical Classifiers:** Department and urgency classifiers use combined word-level (1-2 gram) and character-level (3-5 gram) TF-IDF features with Logistic Regression.
- **Rule-based Logic:** Priority scoring and emotion detection use heuristic rule-based systems rather than end-to-end trained neural models.
- **No Transformer Fine-Tuning:** Transformer models are utilized purely for inference (zero-shot/feature extraction); fine-tuning domain-specific language models is reserved for future iterations.
- **Embeddings:** Dense representation utilizes Sentence-BERT; static word embedding baselines (Word2Vec / FastText) are not currently utilized in the live pipeline.
- **In-Memory Search:** Semantic similarity search operates in-memory across tensors without an external vector database (such as Milvus, Chroma, or Pinecone).
- **Model Confidence:** Department predictions frequently exhibit low confidence on unstructured, natural student sentences due to limited training dataset size.
- **Storage & Routing:** Lift/elevator fault reports can be promoted to `Maintenance` when the complaint contains matching repair cues. Department email routing requires a matching key for each predicted department in Streamlit secrets. Complaints reside in local SQLite (`campuspulse.db`), requiring external persistent database mounting for production deployments.
- **Manual Review:** Positive-sentiment submissions and department predictions below 50% confidence are routed to `Others` for administrative review. The app sends these notifications to `[general].sender_email`; the complaint remains in the dashboard if notification fails.



