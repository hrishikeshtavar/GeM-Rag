import re
import logging
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
import pdfplumber
import fitz

logger = logging.getLogger(__name__)


class TenderMetadata(BaseModel):
    bid_no: str = ""
    ministry: str = ""
    category: str = "Custom Software Development"
    estimated_value_inr: Optional[float] = None
    bid_deadline: str = ""
    mse_applicable: bool = False
    make_in_india: bool = False
    cmmi_level: str = ""
    source_file: str = ""
    page_count: int = 0


class ParsedDocument(BaseModel):
    metadata: TenderMetadata
    sections: dict = Field(default_factory=dict)
    raw_text: str = ""


def extract_text_pdfplumber(pdf_path: Path) -> tuple[str, int]:
    text, pages = "", 0
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = len(pdf.pages)
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text += t + "\n"
    except Exception as e:
        logger.warning(f"pdfplumber failed for {pdf_path.name}: {e}")
    return text, pages


def extract_text_pymupdf(pdf_path: Path) -> tuple[str, int]:
    text, pages = "", 0
    try:
        doc = fitz.open(str(pdf_path))
        pages = doc.page_count
        for page in doc:
            text += page.get_text() + "\n"
        doc.close()
    except Exception as e:
        logger.warning(f"pymupdf failed for {pdf_path.name}: {e}")
    return text, pages


def extract_metadata(text: str, filename: str) -> TenderMetadata:
    meta = TenderMetadata(source_file=filename)

    # Bid number
    for pattern in [r'(GEM/\d{4}/[A-Z]/\d+)', r'Bid\s*No[.:\s]+([A-Z0-9/\-]+)', r'Tender\s*No[.:\s]+([A-Z0-9/\-]+)']:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            meta.bid_no = m.group(1).strip()
            break

    # Ministry
    for kw in ['Ministry of', 'Department of', 'MeitY', 'NIC', 'NICSI']:
        m = re.search(rf'({re.escape(kw)}[^\n,]{{3,80}})', text)
        if m:
            meta.ministry = m.group(1).strip()
            break

    # Estimated value
    for pattern in [r'Estimated\s+Value[:\s]+(?:Rs\.?|INR|₹)\s*([\d,]+)', r'(?:Rs\.?|INR|₹)\s*([\d,]+(?:\.\d+)?)']:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            try:
                meta.estimated_value_inr = float(m.group(1).replace(',', ''))
            except ValueError:
                pass
            break

    # Flags
    meta.mse_applicable = bool(re.search(r'\b(MSE|MSME|micro\s+and\s+small)\b', text, re.IGNORECASE))
    meta.make_in_india = bool(re.search(r'make\s+in\s+india', text, re.IGNORECASE))

    m = re.search(r'CMMI\s+(?:Level\s+)?(\d)', text, re.IGNORECASE)
    if m:
        meta.cmmi_level = f"CMMI Level {m.group(1)}"

    # Deadline
    for pattern in [r'Submission\s+Date[:\s]+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', r'Last\s+Date[:\s]+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})']:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            meta.bid_deadline = m.group(1).strip()
            break

    return meta


SECTION_PATTERNS = [
    r'^(?:\d+\.?\s+)?(eligibility\s+criteria)',
    r'^(?:\d+\.?\s+)?(scope\s+of\s+work)',
    r'^(?:\d+\.?\s+)?(technical\s+specification)',
    r'^(?:\d+\.?\s+)?(terms\s+and\s+conditions)',
    r'^(?:\d+\.?\s+)?(evaluation\s+criteria)',
    r'^(?:\d+\.?\s+)?(payment\s+terms)',
    r'^(?:\d+\.?\s+)?(sla|service\s+level)',
    r'^(?:\d+\.?\s+)?(warranty|support)',
]


def extract_sections(text: str) -> dict:
    sections, current_section, current_text = {}, "preamble", []
    for line in text.split('\n'):
        matched = False
        for pattern in SECTION_PATTERNS:
            if re.match(pattern, line.strip(), re.IGNORECASE):
                if current_text:
                    sections[current_section] = '\n'.join(current_text).strip()
                current_section = line.strip()[:60]
                current_text = [line]
                matched = True
                break
        if not matched:
            current_text.append(line)
    if current_text:
        sections[current_section] = '\n'.join(current_text).strip()
    return sections


def parse_pdf(pdf_path: Path) -> ParsedDocument:
    text, pages = extract_text_pymupdf(pdf_path)
    if len(text.strip()) < 200:
        text, pages = extract_text_pdfplumber(pdf_path)

    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)

    metadata = extract_metadata(text, pdf_path.name)
    metadata.page_count = pages

    logger.info(f"Parsed {pdf_path.name}: {pages} pages, bid_no={metadata.bid_no}")
    return ParsedDocument(metadata=metadata, sections=extract_sections(text), raw_text=text)


def parse_directory(directory: Path) -> list[ParsedDocument]:
    pdfs = list(directory.glob("*.pdf"))
    logger.info(f"Found {len(pdfs)} PDFs in {directory}")
    results = []
    for pdf in pdfs:
        try:
            results.append(parse_pdf(pdf))
        except Exception as e:
            logger.error(f"Failed to parse {pdf.name}: {e}")
    return results
