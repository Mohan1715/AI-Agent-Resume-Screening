"""
Centralized Configuration Module for AI Resume Screening Agent.
Defines system paths, model parameters, scoring weights, skill taxonomies, and UI settings.
"""

import os
from pathlib import Path
from typing import Dict, List, Any


class AppConfig:
    # Base Directories
    BASE_DIR: Path = Path(__file__).resolve().parent
    DATABASE_DIR: Path = BASE_DIR / "database"
    DATABASE_PATH: Path = DATABASE_DIR / "database.db"
    DATA_DIR: Path = BASE_DIR / "data"
    RESUMES_DIR: Path = BASE_DIR / "resumes"
    OUTPUT_DIR: Path = BASE_DIR / "output"
    ASSETS_DIR: Path = BASE_DIR / "assets"
    MODELS_DIR: Path = BASE_DIR / "models"
    STYLES_DIR: Path = BASE_DIR / "styles"
    CSS_PATH: Path = STYLES_DIR / "style.css"
    LOGO_PATH: Path = ASSETS_DIR / "logo.png"

    # Default NLP Model Configuration
    MODEL_NAME: str = "all-MiniLM-L6-v2"
    FALLBACK_MODEL: str = "tfidf"

    # Scoring Weights (Must sum to 1.0)
    DEFAULT_WEIGHTS: Dict[str, float] = {
        "nlp_similarity": 0.40,
        "skill_match": 0.30,
        "experience": 0.15,
        "education": 0.10,
        "projects": 0.05,
    }

    # Candidate Match Tier Thresholds
    MATCH_TIERS: Dict[str, Dict[str, Any]] = {
        "Top Candidate": {"min_score": 85.0, "color": "#10b981", "badge": "🥇 Top Match"},
        "Strong Fit": {"min_score": 70.0, "color": "#06b6d4", "badge": "🥈 Strong Fit"},
        "Moderate Fit": {"min_score": 55.0, "color": "#f59e0b", "badge": "🥉 Moderate Fit"},
        "Potential Match": {"min_score": 40.0, "color": "#8b5cf6", "badge": "⚡ Potential Fit"},
        "Low Fit": {"min_score": 0.0, "color": "#ef4444", "badge": "⚠️ Low Fit"},
    }

    # Standardized Skill Taxonomy
    SKILL_TAXONOMY: Dict[str, List[str]] = {
        "Programming Languages": [
            "python", "c++", "c#", "java", "javascript", "typescript",
            "r", "go", "rust", "scala", "sql", "bash", "shell", "julia", "html", "css"
        ],
        "Machine Learning & AI": [
            "machine learning", "deep learning", "nlp", "natural language processing",
            "computer vision", "reinforcement learning", "scikit-learn", "sklearn",
            "feature engineering", "predictive modeling", "clustering", "classification",
            "regression", "random forest", "xgboost", "lightgbm", "svm"
        ],
        "Deep Learning & LLMs": [
            "pytorch", "tensorflow", "keras", "transformers", "huggingface",
            "bert", "roberta", "llama", "gpt", "sentence-transformers", "sentencetransformer",
            "llm", "rag", "retrieval augmented generation", "prompt engineering",
            "embeddings", "vector databases", "faiss", "pinecone", "chromadb"
        ],
        "NLP & Text Extraction": [
            "spacy", "nltk", "gensim", "cosine similarity", "tf-idf", "tfidf",
            "text mining", "sentiment analysis", "named entity recognition", "ner",
            "topic modeling", "pdfplumber", "pypdf2", "python-docx"
        ],
        "Data Engineering & Databases": [
            "pandas", "numpy", "scipy", "sql", "sqlite", "postgresql", "mysql",
            "mongodb", "redis", "spark", "pyspark", "hadoop", "etl", "data pipelines",
            "data warehousing"
        ],
        "Cloud, MLOps & DevOps": [
            "docker", "kubernetes", "k8s", "aws", "azure", "gcp", "git", "github",
            "ci/cd", "mlflow", "kubeflow", "dvc", "fastapi", "flask", "streamlit",
            "rest api", "microservices", "linux"
        ],
        "Visualization & Tools": [
            "matplotlib", "seaborn", "plotly", "streamlit", "tableau", "power bi",
            "jupyter", "vs code", "git"
        ]
    }

    # Flat list of all standardized skill tokens
    ALL_SKILLS: List[str] = [
        skill for category in SKILL_TAXONOMY.values() for skill in category
    ]

    # Education Degree Hierarchy Scores (Out of 100)
    EDUCATION_HIERARCHY: Dict[str, Dict[str, Any]] = {
        "phd": {"score": 100, "label": "Ph.D. / Doctorate", "aliases": ["ph.d", "phd", "doctorate", "doctor of philosophy"]},
        "masters": {"score": 85, "label": "Master's Degree", "aliases": ["master", "masters", "m.s", "ms", "m.tech", "mtech", "m.sc"]},
        "bachelors": {"score": 70, "label": "Bachelor's Degree", "aliases": ["bachelor", "bachelors", "b.s", "bs", "b.tech", "btech", "b.e", "be", "b.sc"]},
        "associate": {"score": 50, "label": "Associate Degree", "aliases": ["associate", "diploma", "a.s"]},
    }

    @classmethod
    def ensure_directories(cls) -> None:
        """Create necessary directories if they do not exist."""
        directories = [
            cls.DATABASE_DIR,
            cls.DATA_DIR,
            cls.RESUMES_DIR,
            cls.OUTPUT_DIR,
            cls.ASSETS_DIR,
            cls.MODELS_DIR,
            cls.STYLES_DIR,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Initialize workspace directories on config import
AppConfig.ensure_directories()
