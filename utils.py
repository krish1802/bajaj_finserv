from PyPDF2 import PdfReader
import re

def extract_text_chunks(pdf_path, chunk_size=1000, overlap=200):
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"

    # Clean and chunk
    full_text = re.sub(r'\n+', '\n', full_text)
    chunks = []
    for i in range(0, len(full_text), chunk_size - overlap):
        chunk = full_text[i:i+chunk_size]
        if len(chunk) > 100:
            chunks.append(chunk.strip())
    return chunks
