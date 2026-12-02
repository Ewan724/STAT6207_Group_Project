import hashlib, re
from pathlib import Path
import pandas as pd

MARKER = "CV OF THE HIRED CANDIDATE"
CV_HEADER_RE = re.compile(r"Anonymised candidate profile.*?Second Talent", re.IGNORECASE)
GT_HEADER_RE = re.compile(r"Anonymised example.*?Second Talent", re.IGNORECASE)
CV_PAGE_RE = re.compile(r"^CV-\d{3}\s*·\s*page\s*\d+\s*$", re.MULTILINE)
P_PAGE_RE = re.compile(r"^P\d{2}\s*·\s*page\s*\d+\s*$", re.MULTILINE)
P_JD_HEADER_RE = re.compile(r"^P\d{2}\s*·\s*JOB DESCRIPTION\s*·.*$", re.MULTILINE)
P_CV_HEADER_RE = re.compile(r"^P\d{2}\s*·\s*CV OF THE HIRED CANDIDATE\s*$", re.MULTILINE)
HIRED_FOR_RE = re.compile(r"^Hired for:.*$", re.MULTILINE)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize_text(text):
    if text is None: return ""
    text = text.replace("●", "-").replace("•", "-").replace("�", "-")
    text = CV_HEADER_RE.sub("", text)
    text = GT_HEADER_RE.sub("", text)
    text = CV_PAGE_RE.sub("", text)
    text = P_PAGE_RE.sub("", text)
    text = P_JD_HEADER_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def clean_cv_text(text):
    text = normalize_text(text)
    text = HIRED_FOR_RE.sub("", text)
    text = P_CV_HEADER_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def clean_jd_text(text):
    text = normalize_text(text).replace(MARKER, "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def extract_pdf_text(path):
    import pymupdf
    doc = pymupdf.open(str(path))
    pages = [p.get_text("text") for p in doc]
    return "\n".join(pages), len(pages)

def split_gt_pdf(text):
    idx = text.find(MARKER)
    if idx == -1:
        raise ValueError(f"Marker '{MARKER}' not found")
    return clean_jd_text(text[:idx]), clean_cv_text(text[idx + len(MARKER):])

def load_excel(xlsx_path):
    xls = pd.ExcelFile(xlsx_path)
    return pd.read_excel(xls, "JD Examples"), pd.read_excel(xls, "CV Examples")

def mask_pii(text):
    if not text: return text
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    text = re.sub(r"\+?\d[\d\s\-()]{7,}\d", "[PHONE]", text)
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)
    return text
