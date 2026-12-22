"""GitHub release metadata client."""


def get_latest_sdk_version() -> str | None:
    """Return the latest framework GitHub release tag, if available."""
    import httpx

    try:
        response = httpx.get(
            "https://api.github.com/repos/droidrun/mobilerun/releases/latest",
            timeout=10,
            follow_redirects=True,
        )
        response.raise_for_status()
        data = response.json()
        tag = data.get("tag_name") if isinstance(data, dict) else None
        return tag.removeprefix("v") if isinstance(tag, str) and tag else None
    except (httpx.HTTPError, ValueError):
        return None
