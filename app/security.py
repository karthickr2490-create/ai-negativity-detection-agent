import secrets

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    """
    Enforce an API key only when API_KEY is configured.

    Leave API_KEY empty for an intentionally public development endpoint.
    Configure a strong secret for internet-facing deployments.
    """

    if not settings.api_key:
        return

    if not x_api_key or not secrets.compare_digest(
        x_api_key,
        settings.api_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
