import math
import time


def find_period(a: int, N: int) -> int:
    """Return the smallest r > 0 such that a^r = 1 mod N."""
    # Euler's Theorem only guarantees a period if a and N are coprime
    assert math.gcd(a, N) == 1, f"a={a} and N={N} must be coprime"

    # step through a^1, a^2, a^3, ... mod N until we get back to 1
    r = 1
    value = a % N
    while value != 1:
        # a^(r+1) = a^r * a, so each step is just one multiplication
        value = (value * a) % N
        r += 1
    return r


def main() -> None:
    N = 21
    a = 2

    start = time.perf_counter()
    r = find_period(a, N)
    elapsed = time.perf_counter() - start

    print(f"N = {N} ({len(str(N))} digits), a = {a}")
    print(f"period r = {r} ({len(str(r))} digits)")
    print(f"took {elapsed:.3f}s")


if __name__ == "__main__":
    main()
