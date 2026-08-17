"""
AI Resume Screening Agent - Main Streamlit Dashboard Application.
Production-grade HR Candidate Screening platform powered by SentenceTransformers and NLP heuristics.
"""

import os
import json
import logging
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image

# Import modular components
from config import AppConfig
from utils.parser import ResumeParser
from utils.extractor import InformationExtractor
from utils.scorer import CandidateScorer, NLPScorer
from utils.ranking import CandidateRanker
from utils.database import DatabaseManager
from utils.export import DataExporter

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Streamlit Page Configuration
st.set_page_config(
    page_title="AI Resume Screening Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load Custom CSS Style
def load_css():
    css_file = AppConfig.CSS_PATH
    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Initialize Database Manager
db_manager = DatabaseManager()

# Initialize Session State Variables
if "ranked_results" not in st.session_state:
    st.session_state.ranked_results = []
if "current_jd_text" not in st.session_state:
    st.session_state.current_jd_text = ""
if "current_jd_title" not in st.session_state:
    st.session_state.current_jd_title = "Senior AI Engineer"
if "scoring_weights" not in st.session_state:
    st.session_state.scoring_weights = AppConfig.DEFAULT_WEIGHTS.copy()


def main():
    # Sidebar Branding & Navigation
    with st.sidebar:
        if AppConfig.LOGO_PATH.exists():
            st.image(str(AppConfig.LOGO_PATH), use_container_width=True)
        else:
            st.title("🤖 AI Resume Screener")

        st.caption("Enterprise AI Research Associate Challenge")
        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "🚀 Upload & Screening",
                "📊 Analytics Dashboard",
                "🔍 Candidate Search & Profiles",
                "📜 Screening History",
                "⚙️ Settings & Weights",
            ],
            index=0,
        )

        st.markdown("---")
        st.info("💡 **Tip**: Upload a Job Description and multiple candidate resumes in PDF, DOCX, or TXT format to rank candidates using deep NLP similarity.")

    # Page Router
    if page == "🚀 Upload & Screening":
        render_screening_page()
    elif page == "📊 Analytics Dashboard":
        render_analytics_page()
    elif page == "🔍 Candidate Search & Profiles":
        render_candidates_page()
    elif page == "📜 Screening History":
        render_history_page()
    elif page == "⚙️ Settings & Weights":
        render_settings_page()


def render_screening_page():
    st.title("🚀 AI Resume Screening Agent")
    st.markdown("Automated multi-candidate evaluation using **SentenceTransformers** (`all-MiniLM-L6-v2`), weighted NLP feature extraction, and cosine similarity.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("1. Job Description (JD)")
        jd_input_type = st.radio("JD Input Method", ["Paste Text", "Upload File", "Use Sample JD"], horizontal=True)
        
        jd_text = ""
        jd_title = "AI / ML Engineer Position"

        if jd_input_type == "Paste Text":
            jd_text = st.text_area("Paste Job Description Text Here", height=250, value=st.session_state.current_jd_text or "")
        elif jd_input_type == "Upload File":
            jd_file = st.file_uploader("Upload Job Description (TXT / PDF / DOCX)", type=["txt", "pdf", "docx"], key="jd_file")
            if jd_file:
                parsed = ResumeParser.parse_file(jd_file.read(), jd_file.name)
                jd_text = parsed["raw_text"]
                jd_title = Path(jd_file.name).stem
        else:
            sample_jd_path = AppConfig.DATA_DIR / "sample_jd.txt"
            if sample_jd_path.exists():
                with open(sample_jd_path, "r", encoding="utf-8") as f:
                    jd_text = f.read()
                st.success("Loaded pre-configured Sample Job Description!")
                with st.expander("Preview Sample Job Description"):
                    st.text(jd_text[:600] + "...")

    with col2:
        st.subheader("2. Candidate Resumes")
        resume_source = st.radio("Resumes Input Method", ["Upload Resumes", "Use Sample Resumes"], horizontal=True)

        uploaded_files = []
        if resume_source == "Upload Resumes":
            uploaded_files = st.file_uploader(
                "Upload Candidate Resumes (PDF, DOCX, TXT)",
                type=["pdf", "docx", "txt"],
                accept_multiple_files=True,
                key="resumes_uploader",
            )
        else:
            st.info("Uses pre-loaded sample candidate resumes in `resumes/` folder.")
            sample_files = list(AppConfig.RESUMES_DIR.glob("*.*"))
            st.write(f"Found **{len(sample_files)}** sample resumes: " + ", ".join([f.name for f in sample_files]))

    st.markdown("---")
    
    # Process Button
    if st.button("⚡ Run AI Candidate Screening", type="primary", use_container_width=True):
        if not jd_text.strip():
            st.error("Please provide a valid Job Description before running screening.")
            return

        resume_data_list = []

        if resume_source == "Upload Resumes":
            if not uploaded_files:
                st.error("Please upload at least one candidate resume.")
                return
            for u_file in uploaded_files:
                parsed = ResumeParser.parse_file(u_file.read(), u_file.name)
                resume_data_list.append(parsed)
        else:
            sample_files = list(AppConfig.RESUMES_DIR.glob("*.*"))
            for s_file in sample_files:
                with open(s_file, "rb") as f:
                    parsed = ResumeParser.parse_file(f.read(), s_file.name)
                    resume_data_list.append(parsed)

        if not resume_data_list:
            st.error("No valid resume text could be parsed.")
            return

        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()

        results = []
        total = len(resume_data_list)

        for idx, res_item in enumerate(resume_data_list):
            status_text.text(f"Processing candidate {idx + 1} of {total}: {res_item['filename']}...")

            # Run Scorer
            eval_result = CandidateScorer.evaluate_candidate(
                resume_text=res_item["raw_text"],
                jd_text=jd_text,
                weights=st.session_state.scoring_weights,
            )
            eval_result["filename"] = res_item["filename"]
            eval_result["raw_text"] = res_item["raw_text"]
            results.append(eval_result)

            progress_bar.progress(int(((idx + 1) / total) * 100))

        # Rank Candidates
        ranked = CandidateRanker.rank_candidates(results)
        st.session_state.ranked_results = ranked
        st.session_state.current_jd_text = jd_text
        st.session_state.current_jd_title = jd_title

        # Save to SQLite Database
        session_name = f"Screening Run - {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}"
        screening_id = db_manager.save_screening(
            session_name=session_name,
            jd_title=jd_title,
            jd_text=jd_text,
            ranked_results=ranked,
        )

        status_text.text("Screening Complete!")
        progress_bar.empty()
        st.balloons()
        st.success(f"✅ Screening completed successfully! Saved to Database (Session ID: {screening_id}).")

    # Display Results Leaderboard if available
    if st.session_state.ranked_results:
        st.markdown("### 🏆 Candidate Leaderboard")
        ranked = st.session_state.ranked_results
        df_rank = CandidateRanker.to_dataframe(ranked)

        # Download Buttons
        col_dl1, col_dl2 = st.columns([1, 1])
        with col_dl1:
            csv_str, csv_bytes = DataExporter.export_to_csv(ranked)
            st.download_button(
                label="📥 Download Ranking CSV Report",
                data=csv_bytes,
                file_name="ranking.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        with col_dl2:
            json_str, json_bytes = DataExporter.export_to_json(
                st.session_state.current_jd_title, st.session_state.current_jd_title, ranked
            )
            st.download_button(
                label="📄 Export JSON Evaluation Data",
                data=json_bytes,
                file_name="screening_results.json",
                mime="application/json",
                use_container_width=True,
            )

        # Leaderboard Table
        st.dataframe(
            df_rank,
            use_container_width=True,
            column_config={
                "Overall Score (%)": st.column_config.ProgressColumn("Overall Score (%)", min_value=0, max_value=100, format="%.1f%%"),
                "NLP Similarity (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Skill Match (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )


def render_analytics_page():
    st.title("📊 HR Analytics & Candidate Visualizations")

    if not st.session_state.ranked_results:
        st.warning("⚠️ No screening data found. Please run a candidate screening on the 'Upload & Screening' page first.")
        return

    ranked = st.session_state.ranked_results
    df = CandidateRanker.to_dataframe(ranked)

    # Top Metric Cards
    top_cand = ranked[0]
    avg_score = df["Overall Score (%)"].mean()
    top_score = top_cand["final_score"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Candidates", len(ranked))
    m2.metric("Top Candidate Score", f"{top_score}%", delta=f"{top_score - avg_score:.1f}% vs avg")
    m3.metric("Average Match Score", f"{avg_score:.1f}%")
    m4.metric("Top Candidate Name", top_cand["candidate_name"])

    st.markdown("---")

    # Visualizations Grid
    c1, c2 = st.columns(2)
    with c1:
        fig_score = CandidateRanker.create_score_distribution_chart(ranked)
        st.plotly_chart(fig_score, use_container_width=True)

    with c2:
        fig_radar = CandidateRanker.create_top_candidate_radar_chart(top_cand)
        st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("---")
    fig_skill = CandidateRanker.create_skill_frequency_chart(ranked)
    st.plotly_chart(fig_skill, use_container_width=True)


def render_candidates_page():
    st.title("🔍 Candidate Profile & Scorecard Drill-Down")

    if not st.session_state.ranked_results:
        st.warning("⚠️ No screening data found. Please run a screening first.")
        return

    ranked = st.session_state.ranked_results

    # Filters Bar
    col_f1, col_f2, col_f3 = st.columns([1, 1, 2])
    with col_f1:
        min_score = st.slider("Minimum Overall Score (%)", 0, 100, 0)
    with col_f2:
        min_exp = st.number_input("Min Experience (Years)", 0.0, 20.0, 0.0, step=1.0)
    with col_f3:
        search_query = st.text_input("Search Candidate Name / Skill / Email", placeholder="e.g. PyTorch, Alex Mercer")

    filtered = CandidateRanker.filter_candidates(
        ranked, min_score=min_score, min_experience=min_exp, search_query=search_query
    )

    st.write(f"Showing **{len(filtered)}** matching candidate(s)")

    # Candidate Detail Expanders
    for cand in filtered:
        with st.expander(f"Rank #{cand['rank']} - {cand['candidate_name']} ({cand['match_tier']}) - Score: {cand['final_score']}%"):
            c_left, c_right = st.columns([1, 1])

            with c_left:
                st.markdown(f"#### 👤 Candidate Overview")
                st.write(f"**Name:** {cand['candidate_name']}")
                st.write(f"**Email:** {cand['email']}")
                st.write(f"**Phone:** {cand['phone']}")
                st.write(f"**Filename:** `{cand['filename']}`")
                st.write(f"**Experience:** {cand['cand_experience_years']} years ({cand['cand_experience_level']})")
                st.write(f"**Highest Education:** {cand['cand_education']}")

            with c_right:
                st.markdown(f"#### 📈 Sub-Score Breakdown")
                st.progress(int(cand['nlp_score']) / 100, text=f"NLP Similarity: {cand['nlp_score']}%")
                st.progress(int(cand['skill_score']) / 100, text=f"Skill Match: {cand['skill_score']}%")
                st.progress(int(cand['experience_score']) / 100, text=f"Experience Score: {cand['experience_score']}%")
                st.progress(int(cand['education_score']) / 100, text=f"Education Score: {cand['education_score']}%")

            st.markdown("---")
            st.markdown("#### 💡 Score Explanation & Skill Alignment")
            
            exp_info = cand.get("explanation", {})
            st.info(exp_info.get("summary", ""))

            sk_col1, sk_col2 = st.columns(2)
            with sk_col1:
                st.markdown("##### Matched Skills (✔)")
                if cand.get("matched_skills"):
                    for ms in cand["matched_skills"]:
                        st.markdown(f"- <span style='color:#10b981'>✔ {ms.title()}</span>", unsafe_allow_html=True)
                else:
                    st.write("No exact skills matched.")

            with sk_col2:
                st.markdown("##### Missing Skills (✖)")
                if cand.get("missing_skills"):
                    for ms in cand["missing_skills"]:
                        st.markdown(f"- <span style='color:#ef4444'>✖ {ms.title()}</span>", unsafe_allow_html=True)
                else:
                    st.write("No missing skills detected.")


def render_history_page():
    st.title("📜 Screening History & Archive")
    st.markdown("View past screening runs stored in the local SQLite database (`database/database.db`).")

    screenings = db_manager.get_all_screenings()

    if not screenings:
        st.info("No past screenings recorded in database yet.")
        return

    st.write(f"Total Saved Screening Sessions: **{len(screenings)}**")

    for sc in screenings:
        with st.expander(f"Session #{sc['id']}: {sc['session_name']} | Top: {sc['top_candidate']} ({sc['top_score']}%) | Date: {sc['created_at']}"):
            st.write(f"**Job Title:** {sc['jd_title']}")
            st.write(f"**Total Candidates Screened:** {sc['total_candidates']}")

            col_h1, col_h2 = st.columns([1, 1])
            with col_h1:
                if st.button(f"🔄 Load Session #{sc['id']} into Dashboard", key=f"load_{sc['id']}"):
                    results = db_manager.get_screening_results(sc['id'])
                    st.session_state.ranked_results = results
                    st.session_state.current_jd_title = sc['jd_title']
                    st.success(f"Loaded session #{sc['id']}! Go to 'Analytics Dashboard' or 'Candidate Search' to inspect.")

            with col_h2:
                if st.button(f"🗑️ Delete Session #{sc['id']}", key=f"del_{sc['id']}"):
                    db_manager.delete_screening(sc['id'])
                    st.rerun()


def render_settings_page():
    st.title("⚙️ System Configuration & Dynamic Scoring Weights")
    st.markdown("Adjust the weight factors used in candidate ranking calculations. Weights must sum to **100%**.")

    weights = st.session_state.scoring_weights

    w_nlp = st.slider("NLP Semantic Similarity Weight", 0.0, 1.0, float(weights["nlp_similarity"]), step=0.05)
    w_skill = st.slider("Skill Match Weight", 0.0, 1.0, float(weights["skill_match"]), step=0.05)
    w_exp = st.slider("Experience Match Weight", 0.0, 1.0, float(weights["experience"]), step=0.05)
    w_edu = st.slider("Education Match Weight", 0.0, 1.0, float(weights["education"]), step=0.05)
    w_proj = st.slider("Projects Match Weight", 0.0, 1.0, float(weights["projects"]), step=0.05)

    total_weight = w_nlp + w_skill + w_exp + w_edu + w_proj

    st.write(f"Current Total Weight: **{total_weight * 100:.0f}%**")

    if abs(total_weight - 1.0) > 0.001:
        st.error("⚠️ Weights must sum to exactly 100%. Please adjust sliders.")
    else:
        st.success("✅ Valid weight distribution!")
        if st.button("💾 Save Weights Configuration"):
            st.session_state.scoring_weights = {
                "nlp_similarity": w_nlp,
                "skill_match": w_skill,
                "experience": w_exp,
                "education": w_edu,
                "projects": w_proj,
            }
            st.success("Scoring weights updated successfully!")


if __name__ == "__main__":
    main()
