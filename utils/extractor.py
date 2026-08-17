"""
Information Extractor Utility using NLP heuristics and regex patterns.
Extracts Candidate Info, Skills, Education, Work Experience, and Projects from clean text.
"""

import re
import logging
from typing import Dict, List, Any, Optional, Set
from config import AppConfig

logger = logging.getLogger(__name__)


class InformationExtractor:
    """Extracts structured entities (Skills, Experience, Education, Contact, Projects) from text."""

    @staticmethod
    def extract_contact_info(text: str) -> Dict[str, str]:
        """Extracts candidate email, phone number, and social links."""
        # Email Regex
        email_match = re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
        email = email_match.group(0) if email_match else "Not Found"

        # Phone Regex
        phone_match = re.search(
            r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text
        )
        phone = phone_match.group(0) if phone_match else "Not Found"

        # URLs (GitHub / LinkedIn)
        github_match = re.search(r"github\.com/[a-zA-Z0-9_-]+", text, re.IGNORECASE)
        github = github_match.group(0) if github_match else ""

        linkedin_match = re.search(r"linkedin\.com/in/[a-zA-Z0-9_-]+", text, re.IGNORECASE)
        linkedin = linkedin_match.group(0) if linkedin_match else ""

        # Extract Candidate Name (First 2 non-empty lines heuristic)
        name = "Unknown Candidate"
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        for line in lines[:3]:
            # If line is short and doesn't contain email/phone/url
            if len(line) < 50 and "@" not in line and "http" not in line and not re.search(r"\d{5,}", line):
                # Clean header formatting
                cleaned_name = re.sub(r"[^\w\s]", "", line).strip()
                if cleaned_name and len(cleaned_name.split()) <= 4:
                    name = cleaned_name
                    break

        return {
            "name": name,
            "email": email,
            "phone": phone,
            "github": github,
            "linkedin": linkedin,
        }

    @staticmethod
    def extract_skills(text: str) -> Dict[str, Any]:
        """
        Matches resume/JD text against AppConfig skill taxonomy using word boundary regex.
        Returns total skill count, set of unique skill tokens, and categorized dictionary.
        """
        text_lower = text.lower()
        extracted_skills: Set[str] = set()
        categorized_skills: Dict[str, List[str]] = {}

        for category, skill_list in AppConfig.SKILL_TAXONOMY.items():
            found_in_category = []
            for skill in skill_list:
                # Escape special regex characters in skill name like c++, c#
                pattern = r"\b" + re.escape(skill) + r"\b"
                if re.search(pattern, text_lower):
                    extracted_skills.add(skill)
                    found_in_category.append(skill)
            
            if found_in_category:
                categorized_skills[category] = found_in_category

        return {
            "skills": sorted(list(extracted_skills)),
            "skill_count": len(extracted_skills),
            "categorized": categorized_skills,
        }

    @staticmethod
    def extract_experience(text: str) -> Dict[str, Any]:
        """
        Extracts work experience metrics, year ranges, and estimates total professional experience.
        """
        text_lower = text.lower()
        
        # 1. Regex search for explicit year mentions like "5+ years", "3 yrs", "4 years of experience"
        exp_patterns = [
            r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s+experience",
            r"experience\s*(?:of|:)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
            r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+in",
        ]
        
        explicit_years = []
        for pattern in exp_patterns:
            matches = re.findall(pattern, text_lower)
            for m in matches:
                try:
                    explicit_years.append(float(m))
                except ValueError:
                    pass

        # 2. Date ranges pattern matching e.g., "2021 - 2024", "2019 - Present", "Jan 2020 - Dec 2022"
        date_pattern = r"(20\d{2}|19\d{2})\s*(?:-|to|–)\s*(20\d{2}|19\d{2}|present|current)"
        date_matches = re.findall(date_pattern, text_lower)
        
        calculated_years = 0.0
        current_year = 2026

        for start_str, end_str in date_matches:
            try:
                start_yr = int(start_str)
                end_yr = current_year if end_str in ["present", "current"] else int(end_str)
                duration = max(0.5, float(end_yr - start_yr))
                calculated_years += duration
            except ValueError:
                pass

        # Determine total estimated experience
        total_exp = 0.0
        if explicit_years:
            total_exp = max(explicit_years)
        elif calculated_years > 0:
            total_exp = min(calculated_years, 25.0)  # cap reasonable overlap

        # Experience summary classification
        if total_exp >= 7.0:
            level = "Senior / Lead (7+ yrs)"
        elif total_exp >= 4.0:
            level = "Mid-Senior (4-7 yrs)"
        elif total_exp >= 2.0:
            level = "Mid-Level (2-4 yrs)"
        elif total_exp > 0:
            level = "Junior / Entry (1-2 yrs)"
        else:
            level = "Not Specified / Fresh Graduate"

        return {
            "total_years": round(total_exp, 1),
            "level": level,
            "explicit_mentions": explicit_years,
            "date_ranges_found": len(date_matches),
        }

    @staticmethod
    def extract_education(text: str) -> Dict[str, Any]:
        """
        Extracts candidate education level, degree names, fields of study, and institution details.
        """
        text_lower = text.lower()
        detected_degrees = []
        highest_degree = "None Detected"
        highest_score = 0

        # Match degrees against AppConfig degree hierarchy
        for degree_key, info in AppConfig.EDUCATION_HIERARCHY.items():
            for alias in info["aliases"]:
                pattern = r"\b" + re.escape(alias) + r"\b"
                if re.search(pattern, text_lower):
                    detected_degrees.append(info["label"])
                    if info["score"] > highest_score:
                        highest_score = info["score"]
                        highest_degree = info["label"]

        # Extract major / fields of study
        fields_patterns = [
            r"in\s+(computer science|data science|artificial intelligence|machine learning|electrical engineering|software engineering|information technology|mathematics|statistics|physics)",
        ]
        detected_fields = []
        for pat in fields_patterns:
            matches = re.findall(pat, text_lower)
            detected_fields.extend(matches)

        return {
            "highest_degree": highest_degree,
            "score": highest_score,
            "detected_degrees": list(set(detected_degrees)),
            "fields_of_study": [f.title() for f in set(detected_fields)],
        }

    @staticmethod
    def extract_projects(text: str) -> Dict[str, Any]:
        """
        Extracts candidate projects section, counting project titles and tech keywords.
        """
        text_lower = text.lower()
        has_project_section = "project" in text_lower or "projects" in text_lower
        
        # Count project bullet indicators or titles
        project_lines = []
        in_project_section = False
        
        for line in text.split("\n"):
            line_str = line.strip()
            if re.search(r"\b(projects|key projects|personal projects)\b", line_str.lower()):
                in_project_section = True
                continue
            if in_project_section and re.search(r"\b(education|experience|skills|certifications|languages)\b", line_str.lower()):
                in_project_section = False
            
            if in_project_section and line_str:
                project_lines.append(line_str)

        project_count = len([l for l in project_lines if l.startswith("-") or l.startswith("•") or ":" in l])
        if project_count == 0 and has_project_section:
            project_count = max(1, len(project_lines) // 3)

        return {
            "has_projects": has_project_section,
            "project_count": project_count,
            "sample_highlights": project_lines[:6],
        }

    @classmethod
    def extract_all(cls, text: str) -> Dict[str, Any]:
        """
        Pipeline function to extract all structured resume details into a single cohesive dictionary.
        """
        contact = cls.extract_contact_info(text)
        skills_info = cls.extract_skills(text)
        exp_info = cls.extract_experience(text)
        edu_info = cls.extract_education(text)
        proj_info = cls.extract_projects(text)

        return {
            "contact": contact,
            "skills": skills_info["skills"],
            "skill_count": skills_info["skill_count"],
            "categorized_skills": skills_info["categorized"],
            "experience": exp_info,
            "education": edu_info,
            "projects": proj_info,
        }
