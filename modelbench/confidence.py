"""One-sided binomial bounds. These assume independent representative observations."""

import math
from functools import lru_cache


@lru_cache(maxsize=1024)
def upper95(k, n):
    """Clopper-Pearson 95% upper bound for k losses in n pairs."""
    if not n or k == n:
        return 1.0
    if not k:
        return -math.expm1(math.log(0.05) / n)
    lo, hi = k / n, 1.0
    # Evaluate the lower tail by descending from its largest term.
    coeff = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    for _ in range(48):
        p = (lo + hi) / 2
        term = math.exp(coeff + k * math.log(p) + (n - k) * math.log1p(-p))
        cdf = term
        for i in range(k, 0, -1):
            term *= i / (n - i + 1) * (1 - p) / p
            if term < 1e-15 * cdf or not term:
                break
            cdf += term
        if cdf > 0.05:
            lo = p
        else:
            hi = p
    return hi
