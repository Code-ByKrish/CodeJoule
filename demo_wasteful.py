"""Runnable wasteful demo (zero external dependencies) for live benchmarking."""


def run_wasteful(n: int = 3500) -> tuple[int, str]:
    # Intentional nested loop O(n^2) + string concatenation churn
    left = list(range(n))
    right = list(range(0, n * 2, 2))

    matches = 0
    for a in left:
        for b in right:
            if a == b:
                matches += 1

    report = ""
    for i in range(n):
        report += f"{i},"

    return matches, report


if __name__ == "__main__":
    run_wasteful()
