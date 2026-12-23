from io import BytesIO

from pypdf import PdfReader


def extract_pdf_text(
    file_bytes: bytes
) -> str:

    pdf_file = BytesIO(file_bytes)

    reader = PdfReader(pdf_file)

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        if text.strip():
            pages.append(
                f"\n[Page {page_number}]\n{text}"
            )

    return "\n".join(pages)