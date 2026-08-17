"""
Candidate Ranking, Filtering, and Visualization Utilities.
Ranks candidates by overall score, filters by thresholds/skills, and creates Plotly analytics charts.
"""

import logging
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


class CandidateRanker:
    """Ranks candidates, applies custom HR filters, and creates visual metrics charts."""

    @staticmethod
    def rank_candidates(candidate_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Ranks evaluated candidate results by final composite score in descending order.
        Adds rank integer key to each candidate object.
        """
        sorted_candidates = sorted(
            candidate_results, key=lambda c: c.get("final_score", 0.0), reverse=True
        )

        for index, cand in enumerate(sorted_candidates, start=1):
            cand["rank"] = index

        return sorted_candidates

    @staticmethod
    def to_dataframe(ranked_candidates: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Converts ranked candidate dictionary list into a clean Pandas DataFrame.
        """
        rows = []
        for c in ranked_candidates:
            rows.append({
                "Rank": c.get("rank"),
                "Candidate Name": c.get("candidate_name"),
                "Filename": c.get("filename", "N/A"),
                "Match Tier": c.get("match_tier"),
                "Overall Score (%)": c.get("final_score"),
                "NLP Similarity (%)": c.get("nlp_score"),
                "Skill Match (%)": c.get("skill_score"),
                "Experience Match (%)": c.get("experience_score"),
                "Education Score (%)": c.get("education_score"),
                "Projects Score (%)": c.get("projects_score"),
                "Exp Years": c.get("cand_experience_years"),
                "Matched Skills Count": len(c.get("matched_skills", [])),
                "Missing Skills Count": len(c.get("missing_skills", [])),
                "Email": c.get("email"),
            })

        df = pd.DataFrame(rows)
        return df

    @staticmethod
    def filter_candidates(
        candidates: List[Dict[str, Any]],
        min_score: float = 0.0,
        min_experience: float = 0.0,
        required_tier: str = "All",
        search_query: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Filters candidates based on minimum score, experience, match tier, or keyword search.
        """
        filtered = []
        query_lower = search_query.lower().strip()

        for c in candidates:
            # Score filter
            if c.get("final_score", 0) < min_score:
                continue

            # Experience filter
            if c.get("cand_experience_years", 0) < min_experience:
                continue

            # Tier filter
            if required_tier != "All" and c.get("match_tier") != required_tier:
                continue

            # Search query filter (matches name, email, filename, matched skills)
            if query_lower:
                name_match = query_lower in c.get("candidate_name", "").lower()
                email_match = query_lower in c.get("email", "").lower()
                file_match = query_lower in c.get("filename", "").lower()
                skill_match = any(query_lower in s.lower() for s in c.get("cand_skills", []))
                
                if not (name_match or email_match or file_match or skill_match):
                    continue

            filtered.append(c)

        return filtered

    # Visualizations Generator Methods

    @staticmethod
    def create_score_distribution_chart(ranked_candidates: List[Dict[str, Any]]) -> go.Figure:
        """
        Creates a stacked/grouped bar chart of candidate total scores and sub-scores.
        """
        df = CandidateRanker.to_dataframe(ranked_candidates)
        if df.empty:
            return go.Figure()

        fig = px.bar(
            df,
            x="Candidate Name",
            y=["NLP Similarity (%)", "Skill Match (%)", "Experience Match (%)", "Education Score (%)"],
            title="Candidate Sub-Score Breakdown",
            barmode="group",
            color_discrete_sequence=["#06b6d4", "#10b981", "#f59e0b", "#8b5cf6"],
            labels={"value": "Score (%)", "variable": "Score Category"},
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0)",
            plot_bgcolor="rgba(15, 23, 42, 0)",
            font=dict(color="#f8fafc"),
            xaxis_title="Candidate",
            yaxis_title="Percentage Score",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        return fig

    @staticmethod
    def create_skill_frequency_chart(ranked_candidates: List[Dict[str, Any]]) -> go.Figure:
        """
        Creates a horizontal bar chart showing top skills frequency across matched candidates.
        """
        skill_counts: Dict[str, int] = {}
        for c in ranked_candidates:
            for s in c.get("matched_skills", []):
                skill_counts[s.title()] = skill_counts.get(s.title(), 0) + 1

        if not skill_counts:
            return go.Figure()

        df_skills = pd.DataFrame(
            list(skill_counts.items()), columns=["Skill", "Count"]
        ).sort_values(by="Count", ascending=True)

        fig = px.bar(
            df_skills,
            x="Count",
            y="Skill",
            orientation="h",
            title="Most Frequently Matched Skills",
            color="Count",
            color_continuous_scale="Viridis",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0)",
            plot_bgcolor="rgba(15, 23, 42, 0)",
            font=dict(color="#f8fafc"),
        )
        return fig

    @staticmethod
    def create_top_candidate_radar_chart(top_candidate: Dict[str, Any]) -> go.Figure:
        """
        Creates a Radar / Spider chart showing the top candidate's multi-factor skills profile.
        """
        categories = ["NLP Similarity", "Skill Match", "Experience", "Education", "Projects"]
        scores = [
            top_candidate.get("nlp_score", 0),
            top_candidate.get("skill_score", 0),
            top_candidate.get("experience_score", 0),
            top_candidate.get("education_score", 0),
            top_candidate.get("projects_score", 0),
        ]

        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=scores + [scores[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=top_candidate.get("candidate_name", "Top Candidate"),
                line=dict(color="#06b6d4", width=3),
                fillcolor="rgba(6, 182, 212, 0.3)",
            )
        )
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], color="#94a3b8"),
                bgcolor="rgba(15, 23, 42, 0.5)",
            ),
            showlegend=False,
            template="plotly_dark",
            paper_bgcolor="rgba(15, 23, 42, 0)",
            font=dict(color="#f8fafc"),
            title=f"Multi-Dimensional Skill Profile: {top_candidate.get('candidate_name')}",
        )
        return fig
