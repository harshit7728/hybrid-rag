from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


class DocumentChunker:

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150
    ):

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    def split_document(
        self,
        text: str
    ) -> list[str]:

        return self.splitter.split_text(text)