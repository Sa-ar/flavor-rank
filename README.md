# flavor-rank

A two-stage embedding ranker for taste-based recommendation, plus the evaluation
harness that keeps it honest.

Extracted from the recommendation engine behind **[beerolog.com](https://beerolog.com)**,
a live product that asks you a short quiz and returns beers matched to your taste
profile. The application around it — API routes, Postgres/pgvector persistence, auth,
catalog ingestion, the web client — stays in a private repository. What is here is the
part worth reading on its own: the scoring model, and the harness that measures it.

Everything runs offline. No database, no API key, no network.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                    # 57 tests
python eval/run_personas.py  # precision@5 and MRR over six personas
```

```
=== Persona harness (offline projection, alpha=0.6, beta=0.3) ===

  hop-head-ipa-enthusiast                   P@5=0.60  MRR=0.50
  mainstream-comfort-drinker                P@5=0.60  MRR=1.00
  dark-malt-fan                             P@5=0.40  MRR=1.00
  sour-and-funky-craft-nerd                 P@5=0.40  MRR=1.00
  sessionable-wheat-lager-drinker           P@5=0.60  MRR=1.00
  adventurous-omnivore                      P@5=0.80  MRR=1.00

  AGGREGATE   P@5=0.567   MRR=0.917
```

## How the ranker works

A quiz answer sheet is not a query. `baseline_taste.compose_text` turns
`OnboardingAnswers` into a synthetic preference sentence — *"drinks black coffee and
likes real bitterness. loves strongly fizzy drinks. seeks out new and intense
flavors."* — which is what actually gets embedded. The same composer emits a set of
user-facing dials, so the profile the model scores against and the profile the UI shows
are derived from one source rather than drifting apart.

A second, optional composer does the same for tonight's mood (`session_intent`), which
is why the system can tell "usually drinks stouts" apart from "wants something
refreshing right now."

`match_engine.rank` then scores every candidate:

```
score = α·cos(baseline, beer)          # long-run taste
      + (1−α)·cos(session, beer)       # tonight's mood
      + abv_weight·±1                  # in/out of the requested ABV band
      + β·(novelty_affinity − 0.5)·adventurousness
      − avoid_weight·Σ deficit·strength
```

- **α** drops from 0.6 to 0.4 when a session intent is present, so tonight's mood
  outweighs the long-run profile without erasing it. With no session vector, α is
  forced to 1.0 rather than leaving a dead term in the sum.
- **β** re-ranks by novelty, and it is signed: `novelty_affinity − 0.5` means a
  novelty-averse drinker is actively pushed *away* from adventurous beers rather than
  merely not pulled toward them.
- The **avoid penalty** is graded, not a filter. For each flavor family a user rates
  below neutral, the penalty scales with how far below neutral they are times how
  strongly the beer expresses that family. Disliking roast down-ranks stouts; it does
  not delete them from the catalog.
- `beer_flavor_strengths` projects a beer into six flavor families from style keywords
  and colour, and is the single source of truth shared by the avoid penalty and the
  dial-space matcher — so the two never disagree about what a beer tastes like.

`dial_match.py` is a second, lighter matcher for the signed-out preview: it projects
both the user's dials and each beer into the same 12-dimensional dial space and takes
cosine similarity, with no embedding call at all.

## The evaluation harness

Six hand-authored personas run end to end through the real composers and the real
ranker. A returned beer counts as relevant if it is in the persona's `expected_top_5`
or shares a style family with one of them.

Offline, text is vectorised by `eval/offline_embedding.py`: a fixed, inspectable
projection of the composers' sentences into the eight axes the catalog is written in.
**It is not a language model and does not pretend to be one.** It exists so the ranker
can be regression-tested deterministically, on any machine, with no key and no spend.
`--live` swaps in `text-embedding-3-large` for the same personas.

A guard test walks the full enum space of the quiz, generates every sentence the
composer can emit, and asserts each one is either weighted in the projection table or
explicitly listed as carrying no signal. Reword a sentence in the composer and the
test goes red — otherwise that persona would quietly score against a neutral vector
and the harness would keep printing a number that no longer meant anything.

### What the numbers do and don't say

The floor in CI is **a regression gate, not a quality claim**. It sits below the
current score so that an unrelated change which degrades ranking fails the build.
`P@5 = 0.567` on a ten-beer catalog is not a statement about production quality.

Two limitations worth stating plainly:

- **The catalog is ten beers.** Top-5 of ten, with family-level relevance, is a blunt
  instrument. It catches "the ranker broke"; it will not resolve small ranking wins.
- **`--compare-beta` currently reports a delta of 0.000.** Turning the novelty re-rank
  off changes nothing on this fixture. That is a limitation of the fixture rather than
  evidence the term is inert — the metric is too coarse to see it. A term you cannot
  measure is a term you cannot defend, so this is the next thing to fix, with a larger
  catalog and per-persona rank-level comparison instead of P@5.

### Live probes

Two probes hit the real embedding service (`OPENAI_API_KEY` required, a few cents
per run). They answer questions the offline harness structurally cannot:

- `eval/probe_hebrew.py` — the product is bilingual but the catalog is keyed in
  English. This measures Hebrew→English retrieval over ten beers and reports top-1,
  top-5 and MRR. If cross-lingual similarity does not hold up, the fix is to store
  Hebrew catalog text rather than to trust the model to bridge two scripts.
- `eval/probe_hops.py` — do hop *names* carry semantic signal, or does the catalog
  pipeline need to expand "Citra" into "tropical citrus grapefruit passionfruit"
  before embedding? Twenty hop/descriptor pairs against a random-pair baseline.

## Layout

```
flavorrank/
  api_contracts.py          typed quiz, dial and session contracts
  config.py                 the scoring knobs, all env-overridable
  placeholder_catalog.py    ten beers with hand-tuned 8-D vectors
  services/
    match_engine.py         the ranker
    dial_match.py           dial-space matcher for the signed-out preview
    baseline_taste.py       quiz answers -> preference text + dials
    session_intent.py       tonight's mood -> query text
    fuzzy_matcher.py        catalog entity resolution
    embedding_service.py    embedding client behind a Protocol
    abv_band.py
eval/
  run_personas.py           P@5 / MRR harness (offline by default)
  offline_embedding.py      deterministic projection into the catalog's axes
  probe_hebrew.py           cross-lingual retrieval probe (live)
  probe_hops.py             hop-name semantics probe (live)
  personas.json
tests/                      57 tests, no network
```

## Not in this repository

The API layer, Postgres/pgvector persistence and repository classes, authentication,
the real catalog and its ingestion pipeline, the LLM explanation prompts, the rating
feedback loop, and the web client. Those are part of the product, not the model.

## License

MIT
