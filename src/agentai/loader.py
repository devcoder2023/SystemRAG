import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============ دوال قراءة الملفات ============

def load_pdf_file(file_path: str) -> list[Document]:
    """تقرأ ملف PDF وتحوله إلى مستندات (صفحة لكل Document)."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    from pypdf import PdfReader

    raw_docs: list[Document] = []
    reader = PdfReader(file_path)
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            raw_docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": os.path.basename(file_path), 
                        "page": page_num
                    },
                )
            )
    return raw_docs


def load_text_file(file_path: str) -> list[Document]:
    """تقرأ ملف نصي (.txt, .md, إلخ) وتحوله إلى Document واحد."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return [
        Document(
            page_content=content,
            metadata={"source": os.path.basename(file_path)},
        )
    ]


# ============ دالة تقطيع الملفات (Chunking + Overlap) ============

def load_and_chunk_file(
    file_path: str,
    chunk_size: int = 300,
    chunk_overlap: int = 60,
) -> list[Document]:
    """
    تقرأ محتوى ملف (.txt, .md, أو .pdf) وتقسمه إلى Chunks مع تداخل (Overlap)
    للحفاظ على السياق بين نهاية قطعة وبداية القطعة التالية.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        raw_docs = load_pdf_file(file_path)
    else:
        raw_docs = load_text_file(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,        # أقصى عدد أحرف لكل قطعة
        chunk_overlap=chunk_overlap,  # عدد الأحرف المتداخلة بين كل قطعتين متتاليتين
        add_start_index=True,         # يحفظ موقع بداية كل قطعة داخل النص الأصلي
        separators=["\n\n", "\n", ".", " "],
    )

    chunks = splitter.split_documents(raw_docs)

    print(
        f"[LOADER] Loaded '{os.path.basename(file_path)}' -> "
        f"{len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks
