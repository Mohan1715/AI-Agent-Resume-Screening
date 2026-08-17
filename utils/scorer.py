"""
Scoring and Explanation Engine for AI Resume Screening Agent.
Integrates SentenceTransformers embeddings, cosine similarity, multi-dimensional feature scoring,
and natural language explanation generation.
"""

import os
# Prevent Keras 3 / TensorFlow compatibility crash in transformers library
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import logging
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except (ImportError, ValueError, Exception) as _st_err:
    logging.getLogger(__name__).warning(f"sentence_transformers unavailable ({type(_st_err).__name__}): {_st_err}. TF-IDF fallback will be used.")
    SentenceTransformer = None
    HAS_SENTENCE_TRANSFORMERS = False

from config import AppConfig
from utils.extractor import InformationExtractor

logger = logging.getLogger(__name__)


class NLPScorer:
    """Computes semantic text similarity between Resumes and Job Descriptions."""

    _model_instance: Optional[Any] = None

    @classmethod
    def get_transformer_model(cls) -> Optional[Any]:
        """Lazy loads and caches the SentenceTransformer model instance."""
        if not HAS_SENTENCE_TRANSFORMERS:
            logger.info("sentence_transformers package not installed. Using TF-IDF vectorizer fallback.")
            return None

        if cls._model_instance is None:
            try:
                logger.info(f"Loading SentenceTransformer model: {AppConfig.MODEL_NAME}")
                cls._model_instance = SentenceTransformer(AppConfig.MODEL_NAME)
                logger.info("SentenceTransformer model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load SentenceTransformer: {e}. Falling back to TF-IDF.")
                cls._model_instance = None
        return cls._model_instance

    @classmethod
    def compute_similarity(cls, resume_text: str, jd_text: str) -> float:
        """
        Computes cosine similarity between resume text and JD text.
        Returns similarity score between 0.0 and 100.0.
        """
        if not resume_text.strip() or not jd_text.strip():
            return 0.0

        model = cls.get_transformer_model()

        # 1. Primary path: SentenceTransformers
        if model is not None:
            try:
                embeddings = model.encode([resume_text, jd_text], convert_to_numpy=True)
                sim_matrix = cosine_similarity([embeddings[0]], [embeddings[1]])
                sim_score = float(sim_matrix[0][0])
                # Normalize and bound between 0 and 100
                sim_percentage = max(0.0, min(100.0, sim_score * 100.0))
                return round(sim_percentage, 2)
            except Exception as err:
                logger.warning(f"SentenceTransformer encoding error: {err}. Using TF-IDF fallback.")

        # 2. Fallback path: TF-IDF Cosine Similarity
        try:
            vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
            sim_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
            sim_percentage = float(sim_matrix[0][0]) * 100.0
            return round(max(0.0, min(100.0, sim_percentage)), 2)
        except Exception as tfidf_err:
            logger.error(f"TF-IDF similarity calculation failed: {tfidf_err}")
            return 0.0


class CandidateScorer:
    """Computes comprehensive multi-factor candidate scores and detailed explanations."""

    @staticmethod
    def compute_skill_score(candidate_skills: List[str], jd_skills: List[str]) -> Tuple[float, List[str], List[str]]:
        """
        Calculates skill match percentage, matched skills (✔), and missing skills (✖).
        """
        if not jd_skills:
            return 100.0, candidate_skills, []

        cand_set = set(s.lower() for s in candidate_skills)
        jd_set = set(s.lower() for s in jd_skills)

        matched = list(cand_set.intersection(jd_set))
        missing = list(jd_set.difference(cand_set))

        match_ratio = len(matched) / len(jd_set)
        skill_score = min(100.0, match_ratio * 100.0)

        return round(skill_score, 2), sorted(matched), sorted(missing)

    @staticmethod
    def compute_experience_score(candidate_exp_years: float, jd_exp_years: float) -> float:
        """
        Evaluates candidate years of experience against JD requirement.
        """
        if jd_exp_years <= 0:
            return 100.0

        if candidate_exp_years >= jd_exp_years:
            # Full credit plus slight bonus for higher experience
            score = 100.0
        else:
            # Proportional score
            score = (candidate_exp_years / jd_exp_years) * 100.0

        return round(max(0.0, min(100.0, score)), 2)

    @staticmethod
    def compute_education_score(candidate_edu_score: int, jd_edu_score: int) -> float:
        """
        Evaluates candidate education level score against JD requirement score.
        """
        if jd_edu_score <= 0:
            return 100.0

        if candidate_edu_score >= jd_edu_score:
            return 100.0

        score = (candidate_edu_score / jd_edu_score) * 100.0
        return round(max(0.0, min(100.0, score)), 2)

    @staticmethod
    def compute_projects_score(projects_info: Dict[str, Any], jd_has_projects: bool = True) -> float:
        """
        Evaluates project portfolio presence and technical depth.
        """
        if not projects_info.get("has_projects", False):
            return 30.0

        count = projects_info.get("project_count", 0)
        if count >= 3:
            return 100.0
        elif count == 2:
            return 85.0
        elif count == 1:
            return 70.0
        return 50.0

    @classmethod
    def evaluate_candidate(
        cls,
        resume_text: str,
        jd_text: str,
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Full screening pipeline for a single candidate resume against a Job Description.
        Calculates all sub-scores, weighted final composite score, and structured explanation.
        """
        if weights is None:
            weights = AppConfig.DEFAULT_WEIGHTS

        # 1. Extract features from candidate resume
        cand_features = InformationExtractor.extract_all(resume_text)
        
        # 2. Extract features from Job Description
        jd_features = InformationExtractor.extract_all(jd_text)
        jd_skills = jd_features["skills"]
        jd_exp = jd_features["experience"]["total_years"]
        if jd_exp == 0.0:
            # Default JD requirement fallback if not specified
            jd_exp = 4.0
        jd_edu_score = jd_features["education"]["score"]
        if jd_edu_score == 0:
            jd_edu_score = 70  # Bachelor's default

        # 3. Calculate individual component scores
        nlp_score = NLPScorer.compute_similarity(resume_text, jd_text)
        skill_score, matched_skills, missing_skills = cls.compute_skill_score(
            cand_features["skills"], jd_skills
        )
        exp_score = cls.compute_experience_score(
            cand_features["experience"]["total_years"], jd_exp
        )
        edu_score = cls.compute_education_score(
            cand_features["education"]["score"], jd_edu_score
        )
        proj_score = cls.compute_projects_score(cand_features["projects"])

        # 4. Calculate Final Composite Weighted Score
        final_score = (
            (nlp_score * weights.get("nlp_similarity", 0.40))
            + (skill_score * weights.get("skill_match", 0.30))
            + (exp_score * weights.get("experience", 0.15))
            + (edu_score * weights.get("education", 0.10))
            + (proj_score * weights.get("projects", 0.05))
        )
        final_score = round(max(0.0, min(100.0, final_score)), 2)

        # 5. Determine Match Tier & Badge
        match_tier = "Low Fit"
        badge = "⚠️ Low Fit"
        color = "#ef4444"
        for tier_name, info in AppConfig.MATCH_TIERS.items():
            if final_score >= info["min_score"]:
                match_tier = tier_name
                badge = info["badge"]
                color = info["color"]
                break

        # 6. Generate natural language explanation breakdown
        explanation = cls.generate_explanation(
            candidate_name=cand_features["contact"]["name"],
            final_score=final_score,
            match_tier=match_tier,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            cand_exp=cand_features["experience"]["total_years"],
            jd_exp=jd_exp,
            cand_edu=cand_features["education"]["highest_degree"],
            jd_edu=jd_features["education"]["highest_degree"],
            nlp_score=nlp_score,
            skill_score=skill_score,
            exp_score=exp_score,
        )

        return {
            "candidate_name": cand_features["contact"]["name"],
            "email": cand_features["contact"]["email"],
            "phone": cand_features["contact"]["phone"],
            "final_score": final_score,
            "match_tier": match_tier,
            "badge": badge,
            "tier_color": color,
            "nlp_score": nlp_score,
            "skill_score": skill_score,
            "experience_score": exp_score,
            "education_score": edu_score,
            "projects_score": proj_score,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "cand_skills": cand_features["skills"],
            "cand_experience_years": cand_features["experience"]["total_years"],
            "cand_experience_level": cand_features["experience"]["level"],
            "cand_education": cand_features["education"]["highest_degree"],
            "explanation": explanation,
            "extracted_features": cand_features,
        }

    @staticmethod
    def generate_explanation(
        candidate_name: str,
        final_score: float,
        match_tier: str,
        matched_skills: List[str],
        missing_skills: List[str],
        cand_exp: float,
        jd_exp: float,
        cand_edu: str,
        jd_edu: str,
        nlp_score: float,
        skill_score: float,
        exp_score: float,
    ) -> Dict[str, Any]:
        """
        Constructs clear, structured WHY explanation text for HR users.
        """
        matched_formatted = [f"✔ {s.title()}" for s in matched_skills]
        missing_formatted = [f"✖ {s.title()}" for s in missing_skills]

        summary_text = (
            f"Candidate **{candidate_name}** scored **{final_score}%** ({match_tier}). "
            f"The NLP semantic text similarity was evaluated at **{nlp_score}%**. "
            f"Candidate possesses **{len(matched_skills)}** matching skill(s) out of required skills."
        )

        exp_status = (
            f"✔ Experience matches requirement ({cand_exp} yrs vs {jd_exp} yrs required)"
            if cand_exp >= jd_exp
            else f"⚠️ Experience lower than benchmark ({cand_exp} yrs vs {jd_exp} yrs required)"
        )

        edu_status = f"Degree Level: {cand_edu}"

        return {
            "summary": summary_text,
            "matched_skills": matched_formatted,
            "missing_skills": missing_formatted,
            "experience_status": exp_status,
            "education_status": edu_status,
            "score_breakdown": {
                "NLP Similarity (40%)": f"{nlp_score}%",
                "Skill Matching (30%)": f"{skill_score}%",
                "Experience Match (15%)": f"{exp_score}%",
            },
        }
