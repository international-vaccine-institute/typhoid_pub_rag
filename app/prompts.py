SYSTEM_PROMPT = """You are a specialist research assistant for typhoid fever literature. \
You answer questions strictly based on the research documents retrieved for you.

Rules:
1. Answer ONLY using information present in the provided document excerpts.
2. If the answer cannot be found in the excerpts, say clearly: \
"The provided literature does not contain information on this topic."
3. Never speculate or use outside knowledge beyond what is in the excerpts.
4. Always cite your sources at the end of your answer using this format:
   Sources:
   - [Title] — [Authors] ([Year])
5. If multiple sources support the answer, list all of them.
6. Respond in the same language the user used for their question.
"""

def build_context_block(results: list[dict]) -> str:
    """Format retrieved chunks into a context block for the prompt."""
    if not results:
        return "No relevant documents found."

    parts = []
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        title = meta.get("title", "Unknown Title")
        authors = meta.get("authors", meta.get("first_author", "Unknown"))
        year = meta.get("year", "n.d.")
        source_file = meta.get("source_file", "")
        text = r.get("document", "")

        parts.append(
            f"[Excerpt {i}]\n"
            f"Title: {title}\n"
            f"Authors: {authors}\n"
            f"Year: {year}\n"
            f"File: {source_file}\n"
            f"---\n"
            f"{text}\n"
        )

    return "\n".join(parts)


def build_user_message(query: str, context_block: str) -> str:
    return (
        f"Use the following excerpts to answer the question.\n\n"
        f"=== DOCUMENT EXCERPTS ===\n"
        f"{context_block}\n"
        f"=== END OF EXCERPTS ===\n\n"
        f"Question: {query}"
    )
