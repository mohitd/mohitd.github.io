import math
import random
from collections import Counter
from fractions import Fraction

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import ControlledGate
from qiskit.circuit.library import UnitaryGate
from qiskit.primitives import StatevectorSampler

# seeded so the output is the same every run
SEED = 42
random.seed(SEED)
sampler = StatevectorSampler(seed=np.random.default_rng(SEED))


def qft(t: int) -> QuantumCircuit:
    qc = QuantumCircuit(t, name="QFT")

    # start from the most significant qubit (Qiskit's last one) and work down
    for target in reversed(range(t)):
        qc.h(target)
        # rotate by each less significant qubit: the further away, the smaller the rotation
        for control in reversed(range(target)):
            # R_m is a controlled phase gate of 2pi / 2^m
            m = target - control + 1
            qc.cp(2 * math.pi / 2**m, control, target)

    # reverse the qubit order
    for i in range(t // 2):
        qc.swap(i, t - 1 - i)
    return qc


def controlled_multiply(c: int, N: int, n: int) -> ControlledGate:
    # the part where we cheat a little to build the controlled multiply
    # we build |y> -> |c*y mod N> as a permutation matrix by computing every c*y mod N classically
    # in reality for large N, we'd use quantum adders instead.
    matrix = np.zeros((2**n, 2**n))
    for y in range(2**n):
        if y < N:
            matrix[(c * y) % N, y] = 1
        else:
            # n qubits can also hold values from N to 2^n - 1; leave those as identity
            matrix[y, y] = 1
    return UnitaryGate(matrix).control(1)


def period_finding_circuit(a: int, N: int) -> QuantumCircuit:
    # input qubits so that Q = 2^t >= N^2
    t = (N * N - 1).bit_length()
    # output qubits to hold values mod N
    n = N.bit_length()

    x = QuantumRegister(t, "x")
    y = QuantumRegister(n, "y")
    # classical register to hold the measured k
    k = ClassicalRegister(t, "k")
    qc = QuantumCircuit(x, y, k)

    # initialize output register to |1>
    # (note this is 0..01 in binary so only the lowest bit gets an X)
    qc.x(y[0])
    # put input register in an even superposition
    qc.h(x)

    ################################
    # Set up the comb
    ################################
    # a^x is the product of a^(2^i) for each input qubit i that is 1
    # so qubit i controls multiplying by a^(2^i)
    c = a
    for i in range(t):
        gate = controlled_multiply(c, N, n)
        # (label for clarity in the circuit)
        gate.base_gate.label = f"y*{a}^{2**i} mod {N}"
        qc.append(gate, [x[i], *y])
        # repeated squaring
        c = (c * c) % N

    ################################
    # QFT
    ################################
    qc.append(qft(t).to_gate(), x)
    # measure k into the classical register
    qc.measure(x, k)
    return qc


def continued_fraction(frac: Fraction) -> list[int]:
    terms = []
    while True:
        whole = math.floor(frac)
        terms.append(whole)
        remainder = frac - whole
        if remainder == 0:
            return terms
        frac = 1 / remainder


def convergents(terms: list[int]) -> list[Fraction]:
    result = []
    for i in range(len(terms)):
        # rebuild the convergents from the continued fractions list
        value = Fraction(terms[i])
        for b in reversed(terms[:i]):
            value = b + 1 / value
        result.append(value)
    return result


def find_period(a: int, N: int) -> int:
    qc = period_finding_circuit(a, N)
    Q = 2**qc.num_clbits

    # combine guesses across runs, starting from 1 since lcm(1, r) = r
    period = 1
    while True:
        job = sampler.run([qc], shots=1)
        # only ran one circuit so only one result
        result = job.result()[0]
        # the measured bits of the k register from our one shot
        bits = result.data.k.get_bitstrings()[0]
        k = int(bits, 2)
        if k == 0:
            print("\tmeasured k = 0, which tells us nothing")
            continue

        # find the last convergent of k/Q with a denominator less than N
        r = 1
        for fraction in convergents(continued_fraction(Fraction(k, Q))):
            if fraction.denominator < N:
                r = fraction.denominator

        # if s and r share a factor, s/r reduces and we only get a divisor of the period
        # combine it with the earlier guesses using lcm
        period = math.lcm(period, r)
        # the true period is always less than N
        # if the lcm reaches N then one of the guesses was wrong
        # so start over from this one
        if period >= N:
            period = r
        print(f"\tmeasured k = {k}, so k/Q = {k}/{Q} gives r = {r}, lcm so far = {period}")
        if pow(a, period, N) == 1:
            return period
        print(f"\t{a}^{period} mod {N} is not 1, so measure again")


def shors(N: int) -> tuple[int, int]:
    while True:
        # Step 1: pick a random a and check if we got lucky
        a = random.randrange(2, N)
        print(f"a = {a}")
        p = math.gcd(a, N)
        if p > 1:
            print(f"\tlucky! gcd({a}, {N}) = {p}")
            return p, N // p

        # Step 2: find the period with the quantum circuit
        r = find_period(a, N)
        print(f"\tperiod r = {r}")

        # Step 3: r must be even and x must not be 1 or -1 mod N
        # (x = 1 can happen if we measured a k away from the peaks and got a multiple of the period)
        if r % 2 == 1:
            print("\tr is odd, so try another a")
            continue
        x = pow(a, r // 2, N)
        if x == 1 or x == N - 1:
            print(f"\tx = {a}^{r // 2} = {x} mod {N}, so try another a")
            continue

        # Step 4: Congruence of Squares gives us a factor
        p = math.gcd(x - 1, N)
        print(f"\tx = {a}^{r // 2} mod {N} = {x}, so gcd({x} - 1, {N}) = {p}")
        return p, N // p


def main() -> None:
    N = 21

    ################################
    # Visualize QFT
    ################################
    t = 4
    print(f"QFT on {t} qubits")
    print(qft(t).draw(output="text", justify="none", fold=-1))

    ################################
    # Visualize period finding
    ################################
    a = 2
    qc = period_finding_circuit(a, N)
    print(f"\nPeriod finding circuit for N = {N}, a = {a}")
    print(qc.draw(output="text", fold=-1))

    ################################
    # Example frequencies
    ################################
    shots = 4096
    job = sampler.run([qc], shots=shots)
    result = job.result()[0]
    counts = result.data.k.get_counts()
    Q = 2**qc.num_clbits
    print(f"\nMost common k ({shots} shots), expect peaks near multiples of Q/r where Q={Q}")
    for bits, count in Counter(counts).most_common(6):
        print(f"  k = {int(bits, 2)}: {100 * count / shots:.1f}%")

    ################################
    # Run Shor's Algorithm
    ################################
    print(f"\nFactoring N = {N}\n")
    p, q = shors(N)
    print(f"\n{N} = {p} * {q}")


if __name__ == "__main__":
    main()
