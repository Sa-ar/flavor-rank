"""Typed contracts for the taste-profile matcher.

Trimmed to the onboarding/session/scoring types the ranker and the eval
harness actually use. The full product surface (ratings, venues, catalog,
availability, ordering) lives in the private application repo.
"""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, Field

# Onboarding / BaselineTaste
# ---------------------------------------------------------------------------


class CoffeeStyle(StrEnum):
    black = "black"
    milk_based = "milk_based"
    sweet = "sweet"
    none = "none"


class ChocoPref(StrEnum):
    dark_90 = "dark_90"
    dark_70 = "dark_70"
    milk = "milk"
    none = "none"


class Carbonation(StrEnum):
    still = "still"
    light = "light"
    strong = "strong"


class LovePref(StrEnum):
    love = "love"
    okay = "okay"
    avoid = "avoid"


class SourWild(StrEnum):
    bright = "bright"
    funky = "funky"


class BitternessDirect(StrEnum):
    love = "love"
    some = "some"
    wince = "wince"


class RoastedPref(StrEnum):
    # Graded like→dislike for roasted/coffee/dark-roast FLAVOR (bipolar, with a
    # real neutral and a strong-aversion anchor). Distinct from bitterness.
    love = "love"
    like = "like"
    neutral = "neutral"
    dislike = "dislike"
    hate = "hate"


class SweetPref(StrEnum):
    rich = "rich"
    balanced = "balanced"
    dry = "dry"


class StrengthPref(StrEnum):
    light = "light"
    medium = "medium"
    strong = "strong"


class AdventureLevel(StrEnum):
    low = "low"
    medium = "medium"
    high = "high"


class AvoidCue(StrEnum):
    too_bitter = "too_bitter"
    too_sweet = "too_sweet"
    too_heavy = "too_heavy"
    too_dark = "too_dark"


class FlavorCue(StrEnum):
    grapefruit = "grapefruit"
    caramel = "caramel"
    pine = "pine"
    tropical = "tropical"
    banana_bread = "banana_bread"
    citrus_zest = "citrus_zest"
    coffee = "coffee"
    bread_crust = "bread_crust"


class OnboardingAnswers(BaseModel):
    coffee: CoffeeStyle
    # Conditional bitterness confirm — asked only when coffee is ambiguous.
    chocolate: ChocoPref | None = None
    # Direct bitterness anchor — a plain-language check that does not lean on the
    # noisy coffee proxy. Always asked in the quiz; optional here so older
    # payloads (and tests) that omit it stay valid.
    bitterness_direct: BitternessDirect | None = None
    # Graded roasted/coffee-FLAVOR preference. Owns the roasty dial across the
    # full range incl. dislike; optional so older payloads stay valid.
    roasted: RoastedPref | None = None
    water: Carbonation
    sour_foods: LovePref
    # Conditional refinement — asked only when sour_foods == love.
    sour_wild: SourWild | None = None
    smoked_foods: LovePref
    sweet_tooth: SweetPref
    strength: StrengthPref
    adventure: AdventureLevel
    # CATA "what puts you off" — multi-select, fired only on an extreme avoid.
    # max_length bounds the payload at the trust boundary (public endpoint):
    # there are only this many distinct cues, so a longer list is dup-stuffing.
    avoids: list[AvoidCue] = Field(default_factory=list, max_length=4)
    # Optional capstone flavor-cue grid.
    flavor_cues: list[FlavorCue] = Field(default_factory=list, max_length=8)


class BaselineTasteDials(BaseModel):
    """User-facing, editable taste dials derived from onboarding answers."""

    bubbles: Annotated[float, Field(ge=0.0, le=1.0)]
    bitterness: Annotated[float, Field(ge=0.0, le=1.0)]
    # New dials default to neutral so callers (e.g. the recommendations debug path)
    # that omit them stay valid; onboarding always sets explicit values.
    sweetness: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    body: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    abv_affinity: Annotated[float, Field(ge=0.0, le=1.0)] = 0.5
    flavor_family: dict[str, Annotated[float, Field(ge=0.0, le=1.0)]]
    # Keys: malty, hoppy, roasty, fruity, sour, smoky
    novelty_affinity: Annotated[float, Field(ge=0.0, le=1.0)]


# ---------------------------------------------------------------------------
# Session intent
# ---------------------------------------------------------------------------

class Vibe(StrEnum):
    refreshing = "refreshing"
    cozy = "cozy"
    adventurous = "adventurous"
    familiar = "familiar"


class AbvIntent(StrEnum):
    low = "low"
    medium = "medium"
    high = "high"
    any = "any"


class SessionIntent(BaseModel):
    vibe: Vibe
    abv_intent: AbvIntent
    free_text: str = ""


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------


class DominantComponent(StrEnum):
    baseline = "baseline"
    session = "session"
    abv = "abv"
    novelty_positive = "novelty_positive"
    novelty_negative = "novelty_negative"

