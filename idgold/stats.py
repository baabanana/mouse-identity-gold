"""Small statistics helpers without scipy: regularized incomplete beta, Clopper-Pearson interval, rate summaries."""
from __future__ import annotations

import math

_TINY = 1e-300


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d
    for m in range(1, 100000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            return h
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b), for a, b > 0 and 0 <= x <= 1."""
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    if x < 0 or x > 1:
        raise ValueError("x must be in [0, 1]")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def beta_ppf(p: float, a: float, b: float) -> float:
    """Quantile of the Beta(a, b) distribution by bisection on the regularized incomplete beta."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if betainc(a, b, mid) < p:
            low = mid
        else:
            high = mid
        if high - low < 1e-16:
            break
    return (low + high) / 2.0


def clopper_pearson(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson interval for x successes out of n (n >= 1)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if x < 0 or x > n:
        raise ValueError("x must be in [0, n]")
    low = 0.0 if x == 0 else beta_ppf(alpha / 2.0, x, n - x + 1)
    high = 1.0 if x == n else beta_ppf(1.0 - alpha / 2.0, x + 1, n - x)
    return low, high


def rate(x: int, n: int, alpha: float = 0.05) -> dict:
    """{x, n, rate, lo, hi}; rate and interval are None when n == 0."""
    x, n = int(x), int(n)
    if n <= 0:
        return {"x": x, "n": n, "rate": None, "lo": None, "hi": None}
    low, high = clopper_pearson(x, n, alpha)
    return {"x": x, "n": n, "rate": x / n, "lo": low, "hi": high}


def fmt_rate(cell: dict | None, digits: int = 1) -> str:
    """Text for a `rate` dict: `78.7% (393/500, 95% CI 74.8-82.2)`; `-` when undefined."""
    if not cell or cell.get("rate") is None:
        n = 0 if not cell else cell.get("n", 0)
        return f"- (n={n})"
    scale = 100.0
    return f"{cell['rate'] * scale:.{digits}f}% ({cell['x']}/{cell['n']}, 95% CI {cell['lo'] * scale:.{digits}f}-{cell['hi'] * scale:.{digits}f})"


def rule_of_three(n: int) -> float | None:
    """Approximate 95% upper bound when no event was seen in n trials."""
    return None if n <= 0 else 3.0 / n
