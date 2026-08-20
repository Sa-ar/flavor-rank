"""Matcher configuration.

Only the knobs the ranker and the eval harness read. Every value is the
default the production system runs with; override via environment variable
or a local `.env`.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Only needed for the live probes (probe_hebrew, probe_hops). The persona
    # harness and the test suite never touch the network.
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-large"

    # Stage 1: baseline weight when no session intent is present.
    match_alpha: float = 0.6
    # Stage 1: baseline weight when a session intent IS present (lower ->
    # tonight's mood matters more than the long-run profile).
    match_session_alpha: float = 0.4
    # Stage 2: novelty re-rank strength.
    match_beta: float = 0.3
    # Stage 3: bonus/penalty when a beer's ABV matches the session intent band.
    match_abv_weight: float = 0.15
    # Graded penalty for beers strong in a flavor family the user rates below
    # neutral. Soft down-rank, never a hard exclusion.
    match_avoid_weight: float = 0.4
    match_avoid_neutral: float = 0.35
    # Affine rescaling anchors turning raw cosine into a user-facing match %.
    match_cos_floor: float = 0.20
    match_cos_ceiling: float = 0.50


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
