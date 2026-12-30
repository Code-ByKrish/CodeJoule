"""Optimized equivalent of demo_wasteful.py (O(n) set lookup + list join)."""


def run_optimized(n: int = 3500) -> tuple[int, str]:
    left = range(n)
    right_set = set(range(0, n * 2, 2))

    matches = sum(1 for a in left if a in right_set)
    report = "".join(f"{i}," for i in range(n))
    return matches, report


if __name__ == "__main__":
    run_optimized()
