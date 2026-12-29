"""Deterministic piecewise-constant open-loop schedules. The given rate is the peak."""

from statistics import median

PATTERNS = {
    "ramp": tuple(i / 10 for i in range(1, 11)),
    "step": (0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1),
    "burst": (0.25, 1, 0.25, 1, 0.25, 1, 0.25, 1, 0.25),
    "spike": (0.2, 0.2, 0.2, 0.2, 1, 0.2, 0.2, 0.2, 0.2, 0.2),
    "recovery": (0.25, 1, 0.25),
}


def offsets(pattern, peak, duration, limit):
    fractions = PATTERNS[pattern]
    width = duration / len(fractions)
    # Continuous cumulative request count across segment boundaries.
    scheduled = []
    area = 0
    for i, fraction in enumerate(fractions):
        rate = peak * fraction
        next_area = area + rate * width
        while len(scheduled) < next_area - 1e-9:
            if len(scheduled) >= limit:
                raise ValueError("分段流量超过单档请求上限")
            scheduled.append(i * width + (len(scheduled) - area) / rate)
        area = next_area
    # A sentinel lets the supervisor close the window after the last request.
    return scheduled + [duration + 1]


def segments(pattern, load, rows, start, duration):
    fractions = PATTERNS[pattern]
    width = duration / len(fractions)
    groups = [[] for _ in fractions]
    for r in rows:
        idx = int(
            ((r.get("planned") if r.get("planned") is not None else r["start"]) - start + 1e-7) / width
        )
        if 0 <= idx < len(groups):
            groups[idx].append(r)
    result = []
    for ratio, group in zip(fractions, groups):
        delays = [r["e2e_ms"] for r in group if not r["error"]]
        result.append(
            dict(
                target_rps=ratio * load,
                n=len(group),
                actual_rps=len(group) / width,
                goodput=sum(r["good"] for r in group) / width,
                e2e_p50=median(delays) if delays else None,
            )
        )
    return result
