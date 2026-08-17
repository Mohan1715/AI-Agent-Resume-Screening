"""
SQLite Database Storage Utility.
Manages persistent records for screenings, candidates, evaluation results, and audit history.
"""

import os
import json
import sqlite3
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional

from config import AppConfig

logger = logging.getLogger(__name__)


class DatabaseManager:
    """SQLite Database Manager for screening sessions, candidate records, and historical logs."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or AppConfig.DATABASE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        """Returns a connection instance with dictionary row factory."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Creates table schemas if they do not exist."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()

                # Table 1: Screenings Session Header
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS screenings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_name TEXT NOT NULL,
                        jd_title TEXT,
                        jd_text TEXT,
                        total_candidates INTEGER,
                        top_candidate TEXT,
                        top_score REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

                # Table 2: Candidate Profiles
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS candidates (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        filename TEXT NOT NULL,
                        candidate_name TEXT,
                        email TEXT,
                        phone TEXT,
                        parsed_text TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

                # Table 3: Candidate Evaluation Results
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS results (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        screening_id INTEGER,
                        candidate_id INTEGER,
                        candidate_name TEXT,
                        filename TEXT,
                        overall_score REAL,
                        match_tier TEXT,
                        nlp_score REAL,
                        skill_score REAL,
                        exp_score REAL,
                        edu_score REAL,
                        proj_score REAL,
                        exp_years REAL,
                        matched_skills TEXT,
                        missing_skills TEXT,
                        explanation_json TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (screening_id) REFERENCES screenings (id) ON DELETE CASCADE,
                        FOREIGN KEY (candidate_id) REFERENCES candidates (id) ON DELETE CASCADE
                    )
                """)

                # Table 4: History / Audit Log
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        action TEXT NOT NULL,
                        details TEXT,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

                conn.commit()
                logger.info("SQLite database tables initialized successfully.")
        except Exception as e:
            logger.error(f"Error initializing SQLite database: {e}")

    def save_screening(
        self,
        session_name: str,
        jd_title: str,
        jd_text: str,
        ranked_results: List[Dict[str, Any]],
    ) -> int:
        """
        Saves a complete screening run and candidate results to SQLite database.
        Returns the created screening_id.
        """
        if not ranked_results:
            return -1

        top_cand = ranked_results[0].get("candidate_name", "N/A")
        top_score = ranked_results[0].get("final_score", 0.0)

        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Insert Screenings Session
            cursor.execute(
                """
                INSERT INTO screenings (session_name, jd_title, jd_text, total_candidates, top_candidate, top_score)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_name, jd_title, jd_text, len(ranked_results), top_cand, top_score),
            )
            screening_id = cursor.lastrowid

            # Insert Candidate Profiles and Results
            for cand in ranked_results:
                # Candidate record
                cursor.execute(
                    """
                    INSERT INTO candidates (filename, candidate_name, email, phone, parsed_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        cand.get("filename", "unknown"),
                        cand.get("candidate_name"),
                        cand.get("email"),
                        cand.get("phone"),
                        cand.get("raw_text", ""),
                    ),
                )
                candidate_id = cursor.lastrowid

                # Result record
                cursor.execute(
                    """
                    INSERT INTO results (
                        screening_id, candidate_id, candidate_name, filename,
                        overall_score, match_tier, nlp_score, skill_score,
                        exp_score, edu_score, proj_score, exp_years,
                        matched_skills, missing_skills, explanation_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        screening_id,
                        candidate_id,
                        cand.get("candidate_name"),
                        cand.get("filename"),
                        cand.get("final_score"),
                        cand.get("match_tier"),
                        cand.get("nlp_score"),
                        cand.get("skill_score"),
                        cand.get("experience_score"),
                        cand.get("education_score"),
                        cand.get("projects_score"),
                        cand.get("cand_experience_years"),
                        json.dumps(cand.get("matched_skills", [])),
                        json.dumps(cand.get("missing_skills", [])),
                        json.dumps(cand.get("explanation", {})),
                    ),
                )

            # Audit History Log
            cursor.execute(
                "INSERT INTO history (action, details) VALUES (?, ?)",
                ("SCREENING_RUN", f"Screened {len(ranked_results)} candidates for '{session_name}'"),
            )
            conn.commit()
            return screening_id

    def get_all_screenings(self) -> List[Dict[str, Any]]:
        """Retrieves list of all saved screening sessions."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM screenings ORDER BY created_at DESC"
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_screening_results(self, screening_id: int) -> List[Dict[str, Any]]:
        """Retrieves candidate ranking results for a specific screening session."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT r.*, c.email, c.phone, c.parsed_text 
                FROM results r
                LEFT JOIN candidates c ON r.candidate_id = c.id
                WHERE r.screening_id = ?
                ORDER BY r.overall_score DESC
                """,
                (screening_id,),
            )
            rows = cursor.fetchall()
            results = []
            for row in rows:
                r_dict = dict(row)
                r_dict["matched_skills"] = json.loads(r_dict["matched_skills"] or "[]")
                r_dict["missing_skills"] = json.loads(r_dict["missing_skills"] or "[]")
                r_dict["explanation"] = json.loads(r_dict["explanation_json"] or "{}")
                r_dict["candidate_name"] = r_dict["candidate_name"]
                r_dict["final_score"] = r_dict["overall_score"]
                r_dict["cand_experience_years"] = r_dict["exp_years"]
                results.append(r_dict)
            return results

    def delete_screening(self, screening_id: int) -> bool:
        """Deletes a screening session and its associated candidate results."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM results WHERE screening_id = ?", (screening_id,))
                cursor.execute("DELETE FROM screenings WHERE id = ?", (screening_id,))
                cursor.execute(
                    "INSERT INTO history (action, details) VALUES (?, ?)",
                    ("DELETE_SCREENING", f"Deleted screening session ID {screening_id}"),
                )
                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Failed to delete screening {screening_id}: {e}")
            return False

    def search_candidates_db(self, keyword: str) -> List[Dict[str, Any]]:
        """Searches candidates across all historical screenings by name, skills, or email."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            query = "%" + keyword.strip() + "%"
            cursor.execute(
                """
                SELECT r.*, s.session_name, s.jd_title
                FROM results r
                JOIN screenings s ON r.screening_id = s.id
                WHERE r.candidate_name LIKE ? OR r.matched_skills LIKE ? OR r.filename LIKE ?
                ORDER BY r.overall_score DESC
                """,
                (query, query, query),
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
