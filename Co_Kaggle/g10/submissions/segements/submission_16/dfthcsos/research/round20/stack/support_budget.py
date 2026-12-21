"""Optimistic ordered-entry caps for fixed FeMoCo physical-support searches."""

N = 76
OFF = N * (N - 1) // 2
NEEDED = 1_444_981  # Round 17, same fixed packed target


def limits(groups, bases, base_support):
    """Output optimistic caps indexed by number of richer rows granted."""
    b, k = bases, base_support
    cost = []
    for t in range(b + 1):
        diagonal = min(N, b * k + t)
        off = min(OFF, b * k * (k - 1) // 2 + k * t)
        cost.append(2 * diagonal * off + off * (off - 1))
    dp = [0]
    for _ in range(groups):
        extended = [-1] * (len(dp) + b)
        for previous, value in enumerate(dp):
            for t, increment in enumerate(cost):
                extended[previous + t] = max(extended[previous + t], value + increment)
        dp = extended
    return [x + N * N + OFF for x in dp]


if __name__ == "__main__":
    v = limits(135, 7, 5)
    assert (v[0], v[86], v[87]) == (1_322_176, 1_444_806, 1_446_166)
    assert limits(20, 31, 3)[-1] == limits(20, 31, 4)[0]
    for r, b, k in [(135,7,5), (145,7,5), (29,18,4), (20,31,4), (20,31,3), (22,27,4)]:
        cap = limits(r,b,k)
        first = next((i for i, z in enumerate(cap) if z >= NEEDED), None)
        groups = (first+b-1)//b if first is not None else None
        print(r, b, k, cap[0], first, groups, cap[-1])
