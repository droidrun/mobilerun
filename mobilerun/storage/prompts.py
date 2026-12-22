"""Load plain-text guidance for framework screen views."""

from functools import lru_cache
from pathlib import Path

from mobilerun.storage.path_resolver import PathResolver


@lru_cache(maxsize=None)
def load_prompt_text(relative_path: str) -> str:
    """Load a plain-text prompt, preferring a working-directory override."""
    path = PathResolver.resolve(Path("assets/prompts") / relative_path, must_exist=True)
    text = path.read_text(encoding="utf-8")
    return text[:-1] if text.endswith("\n") else text
