"""Demo mode: a generated sample desktop that is safe to organise.

Creates realistic files (PDF, DOCX, code, screenshots, spreadsheets, ...)
inside the app's cache folder – never on the real Desktop.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from storage.database import cache_dir

TEXT_FILES = {
    "resume.pdf": "Alex Morgan Resume. Experience: machine learning engineer. Education: "
                  "B.Tech Computer Science. Skills: Python, PyTorch. Seeking a software engineer position.",
    "job_description.pdf": "Job Description: Machine Learning Engineer. Responsibilities include "
                           "building models. Qualifications: experience with Python. Apply with "
                           "resume and cover letter. Hiring manager interview process.",
    "cover_letter.docx": "Dear Hiring Manager, I am writing to apply for the Machine Learning "
                         "Engineer position. My resume and experience make me a strong candidate.",
    "offer_letter_acme.pdf": "Offer Letter. We are pleased to offer you the position of Engineer. "
                             "Salary, start date and employment terms for the job.",
    "research_paper.pdf": "Attention Is All You Need. Abstract: We propose a new network "
                          "architecture, the Transformer. Experiments on machine translation. "
                          "Related work and references. Conference paper.",
    "literature_review.docx": "Literature Review. This survey reviews prior research on attention "
                              "mechanisms and sequence models. Related work, citations, journal "
                              "and conference papers. Research questions.",
    "arxiv_2310_survey_llm.pdf": "A Survey of Large Language Models. Abstract. This paper reviews "
                                 "research on language models, literature, benchmarks and references.",
    "attention.py": '"""Multi-head attention layer for the transformer model."""\nimport torch\n'
                    "import torch.nn as nn\n\nclass MultiHeadAttention(nn.Module):\n"
                    "    # scaled dot product attention over query key value\n"
                    "    def forward(self, q, k, v):\n        return torch.softmax(q @ k.T, -1) @ v\n",
    "transformer.py": '"""Transformer encoder decoder model in PyTorch."""\nimport torch\n'
                      "from attention import MultiHeadAttention\n\nclass TransformerEncoder(torch.nn.Module):\n"
                      "    # stacked encoder layers with attention and feed forward network\n"
                      "    pass\n",
    "train_model.py": '"""Training loop for the neural network model with PyTorch."""\nimport torch\n'
                      "# training epochs, optimizer, loss, gradient descent, dataset loader\n"
                      "def train(model, dataset):\n    pass\n",
    "invoice_march.pdf": "Invoice #1043. Bill to: Customer. Amount due: 120 USD. Payment terms. "
                         "Tax. Receipt of payment. Bank transfer details.",
    "electricity_bill_april.pdf": "Electricity Bill. Account statement. Amount due and payment "
                                  "date. Tax included. Billing period April.",
    "expenses_2024.xlsx": "Expense Budget Date Amount Category Payment Tax Refund",
    "flight_ticket_goa.pdf": "Boarding pass and flight ticket. Airline booking reference. "
                             "Passenger itinerary Delhi to Goa. Travel date. Hotel reservation.",
    "hotel_booking_goa.pdf": "Hotel booking confirmation. Reservation for travel trip to Goa. "
                             "Check-in date. Itinerary. Booking reference.",
    "grocery_list.txt": "milk eggs bread tomatoes",
    "meeting_notes_standup.md": "# Team Standup Meeting Notes\nAgenda: sprint progress, blockers. "
                                "Minutes recorded. Action items for next meeting.",
    "meeting_minutes_q3_review.docx": "Meeting minutes: Q3 review meeting. Agenda items and "
                                      "decisions. Attendees. Next meeting agenda.",
}
SCREENSHOTS = ["Screenshot 2024-05-01 at 10.12.33.png", "Screenshot 2024-05-02 at 18.40.01.png",
               "Screenshot 2024-06-11 at 09.03.55.png"]
FOLDERS = {"Projects": ["website", "portfolio.md"], "Photos 2023": ["IMG_0001.jpg", "IMG_0002.jpg"]}
APPS = ["Calculator.app", "Visual Studio Code.app"]


def _write_pdf(path: Path, text: str) -> None:
    try:
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=11)
        doc.save(str(path))
        doc.close()
    except Exception:
        path.write_bytes(b"%PDF-1.4\n% demo\n")


def _write_docx(path: Path, text: str) -> None:
    try:
        import docx

        d = docx.Document()
        d.add_heading(path.stem.replace("_", " ").title(), level=1)
        d.add_paragraph(text)
        d.save(str(path))
    except Exception:
        path.write_text(text)


def _write_xlsx(path: Path, text: str) -> None:
    try:
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(text.split()[:7])
        ws.append(["2024-03-01", 120, "Food", "Card", 5, 0, ""])
        wb.save(str(path))
    except Exception:
        path.write_text(text)


def _write_png(path: Path, color: tuple[int, int, int]) -> None:
    try:
        from PIL import Image

        Image.new("RGB", (320, 200), color).save(path)
    except Exception:
        path.write_bytes(b"\x89PNG\r\n\x1a\n")


def create_demo_desktop(root: Path | None = None, reset: bool = True) -> Path:
    """Create (or recreate) the simulated desktop and return its path."""
    root = Path(root) if root else cache_dir() / "demo" / "Desktop"
    if reset and root.exists():
        # Only ever removes the demo folder this module generated.
        if root.name == "Desktop" and "demo" in root.parent.name:
            shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, text in TEXT_FILES.items():
        p = root / name
        if p.suffix == ".pdf":
            _write_pdf(p, text)
        elif p.suffix == ".docx":
            _write_docx(p, text)
        elif p.suffix == ".xlsx":
            _write_xlsx(p, text)
        else:
            p.write_text(text)
    for i, name in enumerate(SCREENSHOTS):
        _write_png(root / name, (40 + 60 * i, 120, 200))
    for folder, children in FOLDERS.items():
        (root / folder).mkdir(exist_ok=True)
        for child in children:
            target = root / folder / child
            if "." in child:
                target.write_text("demo")
            else:
                target.mkdir(exist_ok=True)
    for app in APPS:
        contents = root / app / "Contents"
        contents.mkdir(parents=True, exist_ok=True)
        (contents / "Info.plist").write_text("<plist/>")
    return root
