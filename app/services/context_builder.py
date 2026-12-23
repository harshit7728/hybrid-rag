def build_context(
    documents: list[dict]
) -> str:

    context_parts = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        context_parts.append(
            f"""
SOURCE {index}

Filename: {document["filename"]}


Content:
{document["content"]}
"""
        )

    return "\n\n".join(context_parts)