"""
Resume & Job Description Document Parser Utility.
Supports PDF, DOCX, and TXT file ingestion with resilient fallback parsers and text cleaning.
"""

import os
import re
import logging
from pathlib import Path
from typing import Union, Optional, Tuple, Dict

import pdfplumber
import PyPDF2
from docx import Document

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ResumeParser:
    """Parser class to extract clean text from PDF, DOCX, and TXT files."""

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Cleans and normalizes extracted text.
        Preserves technical symbols like C++, C#, .NET, CI/CD while removing noise.
        """
        if not text:
            return ""

        # Replace non-breaking spaces and line breaks with standard spaces
        text = text.replace("\xa0", " ").replace("\r", "\n")
        
        # Replace multiple horizontal spaces with a single space
        text = re.sub(r"[ \t]+", " ", text)
        
        # Remove non-printable ASCII/Unicode noise while preserving letters, numbers, punctuation
        text = re.sub(r"[^\x00-\x7F\u00C0-\u00FF\u0100-\u017F]+", " ", text)

        # Collapse 3 or more consecutive newlines to 2
        text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)

        return text.strip()

    @classmethod
    def parse_pdf(cls, file_path: Union[str, Path, bytes]) -> str:
        """
        Extracts text from PDF files using pdfplumber with PyPDF2 fallback.
        """
        extracted_text = ""
        
        # 1. Try pdfplumber
        try:
            if isinstance(file_path, (str, Path)):
                with pdfplumber.open(file_path) as pdf:
                    pages_text = []
                    for page in pdf.pages:
                        page_str = page.extract_text()
                        if page_str:
                            pages_text.append(page_str)
                    extracted_text = "\n".join(pages_text)
            else:
                # Handle bytes / BytesIO stream
                import io
                with pdfplumber.open(io.BytesIO(file_path)) as pdf:
                    pages_text = []
                    for page in pdf.pages:
                        page_str = page.extract_text()
                        if page_str:
                            pages_text.append(page_str)
                    extracted_text = "\n".join(pages_text)
        except Exception as e:
            logger.warning(f"pdfplumber failed for file. Attempting PyPDF2 fallback: {e}")
            extracted_text = ""

        # 2. PyPDF2 fallback if pdfplumber returns empty or errors
        if not extracted_text.strip():
            try:
                import io
                if isinstance(file_path, (str, Path)):
                    with open(file_path, "rb") as f:
                        reader = PyPDF2.PdfReader(f)
                        pages_text = [page.extract_text() for page in reader.pages if page.extract_text()]
                        extracted_text = "\n".join(pages_text)
                else:
                    reader = PyPDF2.PdfReader(io.BytesIO(file_path))
                    pages_text = [page.extract_text() for page in reader.pages if page.extract_text()]
                    extracted_text = "\n".join(pages_text)
            except Exception as pdf_err:
                logger.error(f"PyPDF2 fallback also failed: {pdf_err}")

        return cls.clean_text(extracted_text)

    @classmethod
    def parse_docx(cls, file_path: Union[str, Path, bytes]) -> str:
        """
        Extracts text from DOCX files including paragraphs and table contents.
        """
        try:
            if isinstance(file_path, (str, Path)):
                doc = Document(file_path)
            else:
                import io
                doc = Document(io.BytesIO(file_path))

            full_text = []
            
            # Extract paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    full_text.append(paragraph.text.strip())
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_data:
                        full_text.append(" | ".join(row_data))

            return cls.clean_text("\n".join(full_text))
        except Exception as e:
            logger.error(f"Error parsing DOCX file: {e}")
            return ""

    @classmethod
    def parse_txt(cls, file_path: Union[str, Path, bytes]) -> str:
        """
        Extracts text from TXT files using multi-encoding attempt.
        """
        if isinstance(file_path, bytes):
            for encoding in ["utf-8", "latin-1", "cp1252"]:
                try:
                    return cls.clean_text(file_path.decode(encoding))
                except UnicodeDecodeError:
                    continue
            return ""
        
        # File path
        path = Path(file_path)
        for encoding in ["utf-8", "latin-1", "cp1252"]:
            try:
                with open(path, "r", encoding=encoding) as f:
                    return cls.clean_text(f.read())
            except (UnicodeDecodeError, FileNotFoundError) as e:
                continue
        logger.error(f"Failed to read TXT file: {file_path}")
        return ""

    @classmethod
    def parse_file(cls, file_input: Union[str, Path, bytes], filename: str) -> Dict[str, str]:
        """
        Main entry point to parse any supported document type based on extension.
        Returns a dictionary containing filename, extension, and extracted clean text.
        """
        ext = Path(filename).suffix.lower()
        text = ""

        if ext == ".pdf":
            text = cls.parse_pdf(file_input)
        elif ext in [".docx", ".doc"]:
            text = cls.parse_docx(file_input)
        elif ext in [".txt", ".md"]:
            text = cls.parse_txt(file_input)
        else:
            logger.warning(f"Unsupported file format: {ext}")

        return {
            "filename": filename,
            "extension": ext,
            "raw_text": text,
            "char_count": str(len(text)),
            "word_count": str(len(text.split())),
        }
