"""Reference inputs for metrics that accept multiple valid answers."""


def reference_input(reference: str | list[str]) -> str | list[str]:
    """Keep one string for a single answer and a separate list for alternatives."""
    if isinstance(reference, str):
        return reference
    if not isinstance(reference, list) or not reference:
        raise ValueError("Expected at least one reference answer.")
    if any(not isinstance(text, str) for text in reference):
        raise ValueError("Each reference answer must be a string.")
    if len(reference) == 1:
        return reference[0]
    if any(not text.strip() for text in reference):
        raise ValueError("Alternative reference answers must be non-empty.")
    return reference.copy()
