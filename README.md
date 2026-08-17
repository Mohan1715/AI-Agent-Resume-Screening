# 🤖 AI Resume Screening Agent

> **Production-Grade Automated Candidate Evaluation & Ranking Platform**  
> *Built for AI Research Associate & Machine Learning Engineer Challenge*

---

## 📌 Project Overview

The **AI Resume Screening Agent** is an end-to-end intelligent HR technology solution that automatically parses, extracts, evaluates, and ranks multiple candidate resumes against a Job Description (JD). 

Powered by **SentenceTransformers** (`all-MiniLM-L6-v2`), domain-specific NLP entity extractors, and cosine similarity, the system calculates a multi-dimensional weighted match score (0–100%) and provides **structured, human-readable explanations** detailing why each candidate received their specific score.

---

## 🛠️ Architecture & Tech Stack

```
   ┌─────────────────────────────────────────────────────────┐
   │                  User Interface (Streamlit)              │
   └────────────────────────────┬────────────────────────────┘
                                │
   ┌────────────────────────────▼────────────────────────────┐
   │                  Document Parser Utility                │
   │            (pdfplumber / PyPDF2 / python-docx)           │
   └────────────────────────────┬────────────────────────────┘
                                │
   ┌────────────────────────────▼────────────────────────────┐
   │               NLP Information Extractor                 │
   │    (Skills Taxonomy, Experience, Education, Projects)   │
   └────────────────────────────┬────────────────────────────┘
                                │
   ┌────────────────────────────▼────────────────────────────┐
   │                  Scoring & NLP Engine                   │
   │   (SentenceTransformers all-MiniLM-L6-v2 & Cosine Sim)  │
   └────────────────────────────┬────────────────────────────┘
                                │
         ┌──────────────────────┴──────────────────────┐
         ▼                                             ▼
┌──────────────────┐                         ┌──────────────────┐
│ SQLite Database  │                         │ CSV/JSON Exporter│
│   (database.db)  │                         │   (ranking.csv)  │
└──────────────────┘                         └──────────────────┘
```

### **Tech Stack Details**
- **Frontend / UI**: Streamlit 1.31+, Custom CSS (`styles/style.css`), Dark Theme Enterprise Dashboard.
- **Backend & Core Logic**: Python 3.12+, Object-Oriented Design (OOP).
- **Machine Learning / NLP**: `sentence-transformers` (`all-MiniLM-L6-v2`), `scikit-learn` (`cosine_similarity`, `TfidfVectorizer`).
- **Data & Parsing**: `pandas`, `numpy`, `pdfplumber`, `python-docx`, `PyPDF2`.
- **Database**: SQLite3 (`database/database.db`).
- **Visualizations**: Plotly (`plotly.express`, `plotly.graph_objects`), Matplotlib.
- **Utilities & Export**: `pathlib`, `logging`, `json`, `csv`, `Pillow`.

---

## 📂 Project Directory Structure

```
resume-screening-agent/
│
├── app.py                      # Main Streamlit Dashboard Application
├── requirements.txt            # Python Dependencies
├── README.md                   # Technical Documentation & Submission Manual
├── config.py                   # Centralized Configuration & Skill Taxonomy
│
├── database/
│   └── database.db             # Persistent SQLite Database
│
├── data/
│   └── sample_jd.txt           # Sample Job Description
│
├── resumes/
│   ├── sample1.pdf             # Sample Candidate PDF Resume 1
│   ├── sample2.pdf             # Sample Candidate PDF Resume 2
│   ├── sample1.txt             # Sample Candidate TXT Resume 1
│   ├── sample2.txt             # Sample Candidate TXT Resume 2
│   └── sample3.txt             # Sample Candidate TXT Resume 3
│
├── output/
│   └── ranking.csv             # Downloadable CSV Screening Report
│
├── assets/
│   └── logo.png                # Dashboard Branding Asset
│
├── utils/
│   ├── parser.py               # PDF, DOCX, and TXT Parser
│   ├── extractor.py            # Skills, Experience, Education & Project Extractor
│   ├── scorer.py               # SentenceTransformers & Weighted Scoring Engine
│   ├── ranking.py              # Leaderboard Ranking & Analytics Charts
│   ├── database.py             # SQLite CRUD Operations & Audit Trail
│   └── export.py               # CSV and JSON Exporters
│
├── models/                     # Cached Local NLP Models
└── styles/
    └── style.css               # Modern Dark-Mode Enterprise CSS
```

---

## 📊 Weighted Scoring Formula

The final candidate match score is calculated out of **100%** using configurable weighted factors:

| Evaluation Dimension | Weight (%) | Description |
| :--- | :---: | :--- |
| **NLP Semantic Similarity** | **40%** | Cosine similarity of dense `SentenceTransformers` embeddings. |
| **Skill Match** | **30%** | Percentage of JD required skills present in candidate resume. |
| **Experience Match** | **15%** | Candidate total experience years vs JD benchmark. |
| **Education Match** | **10%** | Degree level matching (Ph.D. > Master's > Bachelor's). |
| **Projects Match** | **5%** | Project portfolio count and technical depth. |

---

## ⚡ Quick Start & Run Instructions

### 1. Prerequisites
Ensure **Python 3.10+** (Python 3.12 recommended) is installed on your system.

### 2. Clone / Setup Workspace
Navigate into the project directory:
```bash
cd resume-screening-agent
```

### 3. Install Dependencies
Install all required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
Start the enterprise Streamlit dashboard:
```bash
streamlit run app.py
```

The application will launch in your browser at `http://localhost:8501`.

---

## ✨ Features Walkthrough

1. **Multi-Format Parsing**: Supports PDF, DOCX, and TXT resume files with `pdfplumber` fallback.
2. **Deep Semantic Embeddings**: Leverages transformer models (`all-MiniLM-L6-v2`) to capture context beyond keyword matching.
3. **Structured Explanations**: Generates explicit green checkmark (✔) matched skill lists and red cross (✖) missing skill alerts for HR recruiters.
4. **Interactive Leaderboard**: Sorts candidates into Match Tiers (🥇 Top Match, 🥈 Strong Fit, 🥉 Moderate Fit, ⚡ Potential Fit, ⚠️ Low Fit).
5. **Plotly Analytics**: Features Sub-Score Comparison Bar Charts, Top Candidate Radar Charts, and Skill Frequency Histograms.
6. **SQLite Storage**: Archives screening sessions and candidate profiles for future querying.
7. **One-Click CSV Export**: Exports detailed reports directly to `output/ranking.csv` or downloadable CSV/JSON bytes.

---

## 🔮 Future Improvements

- **Fine-Tuned Domain Embeddings**: Fine-tuning SentenceTransformers on domain-specific IT resume-JD datasets.
- **LLM Reasoning Agent**: Integrating LLaMA-3 / GPT-4 for interactive candidate interview question generation.
- **OCR Integration**: Adding Tesseract OCR for scanned PDF image resumes.

---

## 📜 License

This project is submitted under the **MIT License**. Created for the AI Research Associate Hiring Challenge.
