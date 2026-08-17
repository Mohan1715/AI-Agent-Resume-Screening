"""
Export Utilities for AI Resume Screening Agent.
Exports candidate evaluations and rankings to downloadable CSV and JSON files.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import pandas as pd

from config import AppConfig

logger = logging.getLogger(__name__)


class DataExporter:
    """Handles formatting and exporting candidate evaluation results to CSV and JSON."""

    @staticmethod
    def export_to_csv(
        ranked_candidates: List[Dict[str, Any]],
        output_file: Optional[Path] = None,
    ) -> Tuple[str, bytes]:
        """
        Exports candidate rankings to a clean CSV format.
        Saves output to file and returns CSV string + UTF-8 bytes for Streamlit download.
        """
        if output_file is None:
            output_file = AppConfig.OUTPUT_DIR / "ranking.csv"

        rows = []
        for cand in ranked_candidates:
            matched_str = ", ".join(cand.get("matched_skills", []))
            missing_str = ", ".join(cand.get("missing_skills", []))
            
            rows.append({
                "Rank": cand.get("rank"),
                "Candidate Name": cand.get("candidate_name"),
                "Match Tier": cand.get("match_tier"),
                "Overall Score (%)": cand.get("final_score"),
                "NLP Similarity (%)": cand.get("nlp_score"),
                "Skill Match (%)": cand.get("skill_score"),
                "Experience Match (%)": cand.get("experience_score"),
                "Education Score (%)": cand.get("education_score"),
                "Projects Score (%)": cand.get("projects_score"),
                "Experience Years": cand.get("cand_experience_years"),
                "Degree": cand.get("cand_education"),
                "Matched Skills": matched_str,
                "Missing Skills": missing_str,
                "Email": cand.get("email"),
                "Phone": cand.get("phone"),
                "Filename": cand.get("filename"),
            })

        df = pd.DataFrame(rows)
        
        # Save to disk
        output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_file, index=False)
        logger.info(f"Screening results exported to CSV at: {output_file}")

        csv_string = df.to_csv(index=False)
        csv_bytes = csv_string.encode("utf-8")
        return csv_string, csv_bytes

    @staticmethod
    def export_to_json(
        session_name: str,
        jd_title: str,
        ranked_candidates: List[Dict[str, Any]],
    ) -> Tuple[str, bytes]:
        """
        Exports complete screening session to structured JSON report.
        """
        export_payload = {
            "session_name": session_name,
            "jd_title": jd_title,
            "total_candidates": len(ranked_candidates),
            "generated_at": pd.Timestamp.now().isoformat(),
            "candidates": ranked_candidates,
        }

        json_string = json.dumps(export_payload, indent=2, default=str)
        json_bytes = json_string.encode("utf-8")
        return json_string, json_bytes
