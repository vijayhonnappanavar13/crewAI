import os
import re
from typing import List, Dict, Any
import pypdf

class PDFService:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def extract_text_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Extract text page by page from a PDF file.
        Returns a list of dicts with 'page' and 'text'.
        """
        pages_content = []
        reader = pypdf.PdfReader(file_path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            # Clean up excessive whitespace
            clean_text = re.sub(r'\s+', ' ', text).strip()
            if clean_text:
                pages_content.append({"page": page_num, "text": clean_text})
        return pages_content

    def chunk_text(self, pages_content: List[Dict[str, Any]], filename: str) -> List[Dict[str, Any]]:
        """
        Chunks page text into overlapping windows of size chunk_size.
        """
        chunks = []
        chunk_counter = 0

        for page_info in pages_content:
            page_num = page_info["page"]
            text = page_info["text"]
            
            if not text:
                continue

            words = text.split(' ')
            start = 0
            
            while start < len(words):
                end = min(start + self.chunk_size, len(words))
                chunk_words = words[start:end]
                chunk_str = " ".join(chunk_words).strip()
                
                if chunk_str:
                    chunk_counter += 1
                    chunk_id = f"{filename}_p{page_num}_c{chunk_counter}"
                    chunks.append({
                        "id": chunk_id,
                        "text": chunk_str,
                        "metadata": {
                            "source": filename,
                            "page": page_num,
                            "chunk_index": chunk_counter,
                            "text": chunk_str
                        }
                    })

                if end >= len(words):
                    break
                
                # Advance start index accounting for overlap
                start += max(1, self.chunk_size - self.chunk_overlap)

        return chunks

    def process_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        filename = os.path.basename(file_path)
        pages_content = self.extract_text_from_pdf(file_path)
        return self.chunk_text(pages_content, filename)
