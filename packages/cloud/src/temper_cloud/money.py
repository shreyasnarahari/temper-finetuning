"""Integer micro-dollars. No launch decision depends on binary floating point."""

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

MICRO = 1_000_000
HOUR = 3600


def micro_usd(amount: Decimal | int | str) -> int:
    """Convert dollars to whole micro-dollars. Fractions round down, against the spender."""
    return int((Decimal(amount) * MICRO).to_integral_value(ROUND_FLOOR))


def charge(rate_per_hour: int, seconds: float) -> int:
    """Cost of a duration, rounded up."""
    exact = Decimal(rate_per_hour) * Decimal(str(seconds)) / HOUR
    return int(exact.to_integral_value(ROUND_CEILING))


def affordable_seconds(balance: int, rate_per_hour: int) -> int:
    """Whole seconds that a balance can buy."""
    return balance * HOUR // rate_per_hour


def format_usd(amount: int) -> str:
    return f"${Decimal(amount) / MICRO:.4f}"
