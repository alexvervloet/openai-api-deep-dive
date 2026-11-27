"""
Cost estimation for OpenAI chat models.

OpenAI bills you per *token*, and charges a different rate for tokens you send
(input / "prompt" tokens) versus tokens the model generates back (output /
"completion" tokens). Output tokens are usually several times more expensive
than input tokens, which is why a chatty model can cost more than you expect.

Prices are quoted per 1,000,000 tokens. We store them that way below and divide
when we estimate.

PRICES CHANGE. The numbers below are a snapshot (checked 2026-09-15) and may be
    out of date by the time you read this. Always confirm against the official
    pricing page:
        https://developers.openai.com/api/docs/pricing
    Treat this module as a *teaching tool*, not a billing source of truth.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    """Price in US dollars per 1,000,000 tokens."""
    input_per_1m: float
    output_per_1m: float


# A small, representative slice of the catalog. Add more as you explore.
# Verified against the pricing page on 2026-11-26. (input $/1M, output $/1M)
#
# Read the shape of this table, not just the numbers. Each generation has a
# flagship, a mid tier, and a cheap tier, and the spread between them is roughly
# 25x. Picking the right tier for a task saves far more than any prompt tweak.
PRICING: dict[str, ModelPrice] = {
    # GPT-6.2, released 2026-11-17. Neither takes reasoning_effort="none".
    "gpt-6.2-astra":   ModelPrice(input_per_1m=8.00, output_per_1m=40.00),
    "gpt-6.2-sol":     ModelPrice(input_per_1m=2.00, output_per_1m=10.00),
    # Current generation. gpt-6-luna is this repo's default.
    "gpt-6-astra":     ModelPrice(input_per_1m=10.00, output_per_1m=50.00),
    "gpt-6.1-terra":   ModelPrice(input_per_1m=1.00, output_per_1m=5.00),
    "gpt-6.1-sol":     ModelPrice(input_per_1m=2.00, output_per_1m=10.00),
    "gpt-6-sol":       ModelPrice(input_per_1m=2.00, output_per_1m=10.00),
    "gpt-6-luna":      ModelPrice(input_per_1m=0.10, output_per_1m=0.50),
    # Sol's $4/$20 is promotional through 2026-11-30; it was $5/$30.
    "gpt-5.6-sol":     ModelPrice(input_per_1m=4.00, output_per_1m=20.00),
    "gpt-5.6-terra":   ModelPrice(input_per_1m=2.00, output_per_1m=12.00),
    "gpt-5.6-luna":    ModelPrice(input_per_1m=0.20, output_per_1m=1.20),
    "gpt-5.5":         ModelPrice(input_per_1m=5.00, output_per_1m=30.00),
    # The 5.4 line, the repo's previous default. gpt-5.4-nano is deprecated and
    # shuts down 2027-04-01; gpt-6-luna replaces it at half the price.
    "gpt-5.4":         ModelPrice(input_per_1m=2.50, output_per_1m=15.00),
    "gpt-5.4-mini":    ModelPrice(input_per_1m=0.75, output_per_1m=4.50),
    "gpt-5.4-nano":    ModelPrice(input_per_1m=0.20, output_per_1m=1.25),
    # The original GPT-5 small tiers: their only snapshots shut down 2026-12-11.
    # OpenAI names gpt-6.1-terra (for mini) and gpt-6-luna (for nano) as replacements.
    "gpt-5-mini":      ModelPrice(input_per_1m=0.25, output_per_1m=2.00),
    "gpt-5-nano":      ModelPrice(input_per_1m=0.05, output_per_1m=0.40),
    # Previous generation. Its snapshots shut down 2027-01-14; gpt-6-luna replaces both.
    "gpt-4o":          ModelPrice(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4o-mini":     ModelPrice(input_per_1m=0.15, output_per_1m=0.60),
}

# Embedding models (see examples/11_embeddings.py) are billed differently: there
# is no "output" to generate, so you only pay for the tokens you send in. We keep
# them in their own table with a single price per 1M tokens.
EMBEDDING_PRICING: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return the estimated cost in USD for a request/response.

    Raises KeyError with a helpful message if we don't know the model's price.
    """
    if model not in PRICING:
        known = ", ".join(sorted(PRICING))
        raise KeyError(
            f"No pricing on file for {model!r}. "
            f"Known models: {known}. "
            f"Add it to PRICING in utils/pricing.py (check the pricing page first)."
        )
    price = PRICING[model]
    input_cost = input_tokens / 1_000_000 * price.input_per_1m
    output_cost = output_tokens / 1_000_000 * price.output_per_1m
    return input_cost + output_cost


def estimate_embedding_cost(model: str, input_tokens: int) -> float:
    """Return the estimated cost in USD for embedding `input_tokens` tokens.

    Embeddings have no output tokens, so cost depends only on the input.
    """
    if model not in EMBEDDING_PRICING:
        known = ", ".join(sorted(EMBEDDING_PRICING))
        raise KeyError(
            f"No embedding pricing on file for {model!r}. "
            f"Known models: {known}. "
            f"Add it to EMBEDDING_PRICING in utils/pricing.py (check the pricing page first)."
        )
    return input_tokens / 1_000_000 * EMBEDDING_PRICING[model]


def format_cost(usd: float) -> str:
    """Pretty-print a cost. Tiny amounts get more decimal places so they don't
    just show up as ``$0.00`` and look free (they aren't!)."""
    if usd < 0.01:
        return f"${usd:.6f}"
    return f"${usd:.4f}"


if __name__ == "__main__":
    # Run `python utils/pricing.py` for a quick demo / sanity check.
    demo_model = "gpt-6-luna"
    cost = estimate_cost(demo_model, input_tokens=1_000, output_tokens=500)
    print(f"{demo_model}: 1,000 in + 500 out  ->  {format_cost(cost)}")

    embed_model = "text-embedding-3-small"
    embed_cost = estimate_embedding_cost(embed_model, input_tokens=1_000)
    print(f"{embed_model}: 1,000 in  ->  {format_cost(embed_cost)}")
