import os
import logging
import fitz  # PyMuPDF

logger = logging.getLogger("discharge_agent.extractor")

def extract_text_from_pdf(file_path: str) -> str:
    """
    Extracts plain text from a patient note PDF file page by page.
    Returns an error message string on failure to ensure the agent loop handles the error gracefully.
    """
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        return f"ERROR_FILE_NOT_FOUND: The file at '{file_path}' does not exist."
    
    try:
        doc = fitz.open(file_path)
        text_parts = []
        for i, page in enumerate(doc):
            page_text = page.get_text()
            text_parts.append(f"--- Page {i+1} ---\n{page_text}")
        doc.close()
        
        full_text = "\n".join(text_parts)
        if not full_text.strip():
            return "WARNING_EMPTY_FILE: The PDF file was successfully opened but contained no extractable text."
        return full_text
        
    except Exception as e:
        logger.error(f"Failed to extract PDF {file_path}: {e}")
        return f"ERROR_READING_FILE: An exception occurred while reading the PDF: {str(e)}"
