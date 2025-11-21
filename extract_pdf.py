import pdfplumber

pdf_path = r"d:\preperation\intraintel.ai\Assessment for AI developer and candidates.pdf"

with pdfplumber.open(pdf_path) as pdf:
    text = "\n\n=== PAGE BREAK ===\n\n".join([page.extract_text() for page in pdf.pages])
    print(text)
