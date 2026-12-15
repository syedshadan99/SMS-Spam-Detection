def clean_simple(text: str) -> list[str]:
    if not text:
        return []
    letters_only = "".join(char.lower() if char.isalpha() or char.isspace() else " " for char in str(text))
    return letters_only.split()
