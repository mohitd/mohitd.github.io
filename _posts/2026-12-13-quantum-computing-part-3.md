---
layout: post
title: "Quantum Computing - Part 3: Shor's Algorithm"
excerpt: "We'll build and implement our second major quantum algorithm: Shor's Algorithm for factoring large numbers."
comments: true
---

In the [previous post](/quantum-computing-part-2), we looked at a serious application of Quantum Computing: Grover's Algorithm for search. We went through the various derivations and intuitions and finally built the circuit and demonstrated its use at solving boolean satisfiability problems.

In this post, we'll look at the most famous quantum algorithm: Shor's Algorithm for factoring large numbers. Similar to the structure of Grover's Algorithm, we'll walk through a black-box example and then proceed to derive it. Along the way we'll rehash and apply the Fourier transform to help us find the periodicity we need for finding multiples of the prime factors. Then we'll need to develop a quantum version of the Fourier Transform so we can get the quantum speedup. Finally we'll build the circuit and apply it to some smaller numbers.

# Introduction to Shor's Algorithm

Shor's Algorithm is a quantum computing algorithm invented by Peter Shor in 1994 to take a composite number $N$ and factorize it into its two prime factors $p$ and $q$. This is particularly useful for cryptography, specifically for cracking the same RSA encryption used by individuals, banks, and other organizations. RSA is the backbone of digital encryption, and Shor's Algorithm is a polynomial time quantum algorithm that can be used to figure out the private keys to an RSA-encrypted message.

RSA is a type of encryption developed by MIT researchers Ron Rivest, Adi Shamir, and Leonard Adleman (hence RSA, their last initials) in 1977. Its entire premise is built on taking two very large prime numbers, multiplying them together, and using that result to encrypt and decrypt. It uses a **public key** and **private key** where the former is used to encrypt and the latter to decrypt. We release our public key out into the wild for anyone to use to encrypt messages into ciphertext which is safe since the public key is only used for encryption. But we hold the private key so that we can decrypt ciphertext intended for only us. The encryption algorithm itself is fairly simple but relies on heavy number theory for its security (I won't go into the "why" as much).

1. Pick two large prime numbers $p$ and $q$ and compute their product $N=pq$.
2. Compute Carmichael's totient function $\lambda(N)=\lcm(p-1,q-1)$ where $\lcm(a, b)$ is the least common multiple between $a$ and $b$.
3. Pick an $\eta\in(1,\lambda(N))$ that's coprime to $\lambda(N)$ (coprime meaning they share no common factors)
4. Compute $\delta$, the modular multiplicative inverse of $\eta$ such that $\eta\delta\equiv 1\bmod\lambda(N)$.

The public key is the tuple $(N, \eta)$ and the encryption function to create ciphertext from a message is $c(m)=m^\eta\bmod N$. We can break down a plaintext message into ASCII values to convert the characters into numbers that we can use RSA encryption on. The private key is the tuple $(N, \delta)$ and the decryption function is identical to encryption except we take to the power of $\delta$ instead of $\eta$: $m(c)=c^\delta\bmod N$. This works because we've defined $\delta$ to be the modular multiplicative inverse.

As we can see from the algorithm, it's entirely dependent on picking large prime numbers $p$ and $q$ and multiplying them together into a composite number $N$ and the rest of the algorithm depends on those values. When we release our public key, we're required to release $N$ as part of the key and Shor's algorithm "cracks" this by finding the $p$ and $q$ that $N$ is made of. Classically speaking, the simplest way to factor is to test all prime numbers up to $\sqrt{N}$. This is obviously intractable for large $N$. More sophisticated methods like Pollard's Rho and the Quadratic Sieve exist that are better. The best classical algorithm we have at the time of this writing is the General Number Field Sieve (GNFS). This is sub-exponential but still super-polynomial! Remember that Shor's Algorithm is polynomial, specifically $\mathcal{O}(n^3)$ where $n$ is the number of bits used to represent $N$, i.e., $\lceil\log_2 N\rceil$.

Similar to what we did for Grover's Algorithm, let's walk through a concrete, black-box example with a small $N$ just to get the sketch. This is less intuitive than Grover's algorithm since it relies on some Number Theory concepts but the algebraic derivation in the next section will demystify that. Let's use $N=21$ to start since we know the prime factorization of that is 3 and 7. The idea is to pick some value $a\in(1, N)$ and list its powers $\bmod N$ like $a^b\bmod N$. Let's use $a=2$ and list the powers. If we take powers $\bmod N$, the values will eventually repeat and we need to find that number of powers it takes before the sequence repeats. For the case of $2^b\bmod 21$, the sequence repeats after 6 powers (try this yourself!). Then we can use Number Theory to find one factor: $\gcd(2^{\frac{6}{2}}-1, N)=\gcd(8-1,N)=\gcd(7,21)=7$. Then we can find the other factor trivially: $\frac{21}{7} = 3$ and we're done! That felt like a lot of seemingly unrelated steps and leaps but that's the point of the rest of this post!

# Algebraic Derivation

Now let's try to derive Shor's Algorithm ourselves and understand the "Why?" between steps. If you were thinking that we were making leaps of faith in the example, you're right that there are Number Theory theorems mixed into Shor's Algorithm since factorization has been of interest in Number Theory for centuries! Ok so let's start with the premise that we have $N=pq$ where we know $N$ (from the public key for example) and want to find $p$ and $q$. As mentioned, trying to randomly guess a $p$ or $q$ is intractable for large $N$. We can simplify the problem a bit: rather than trying to guess the exact $p$, let's try to find a multiple of it. In other words, we want to find a number $z$ such that $\gcd(z, N)=p$. This is an easier problem since there are many more multiples of $p$ than an exact $p$ so the target is much larger, and computing the $\gcd$ is very efficient from Euclid's Algorithm (which is $\mathcal{O}(\log \min(a,b))$ in its two arguments). But we still can't randomly guess values of $z$ since that's no different than trying to randomly guess values of $p$. We need some structure to find a "good" value of $z$. And for that, we turn to Number Theory! We open up our big book of Number Theory theorems, lemmas, and corollaries and try to find the most relevant ones. The most relevant is called the **Congruence of Squares**.

**Congruence of Squares**. If $x^2\equiv y^2\bmod N$ and $x\nequiv\pm y\bmod N$, then $\gcd(x\pm y, N)$ is a nontrivial factor of $N$.

This slots directly into our quest to find $z$ such that $\gcd(z, N)=p$! As a special case, we can fix $y=1$ to make our lives easier so if we have an $x$ such that $x^2\equiv 1\bmod N$ and $x\nequiv\pm 1\bmod N$, then $\gcd(x\pm 1, N)$ is a nontrivial factor of $N$. Unfortunately, finding an $x$ like this is equally as hard as factoring. Yet again we can draw from Number Theory to help us. Euler's Theorem tells us if two numbers $a$ and $N$ are coprime, i.e., $\gcd(a, N)=1$, then $a^{\phi(N)}\equiv 1\bmod N$ where $\phi(N)$ is Euler's totient function that returns the number of integers less than $N$ that are coprime to it. For $N=pq$, $\phi(N)=(p-1)(q-1)$ so using $\phi(N)$ means we need to know $p$ and $q$ in the first place! However it does tell us that there exists *some* power $b$ such that $a^b\equiv 1\bmod N$. And if that $b$ is even, then $\left(a^{\frac{b}{2}}\right)^2 = a^b\equiv 1\bmod N$ and therefore $x=a^{\frac{b}{2}}$ is the same $x$ we apply in Congruence of Squares. Then we use $\gcd$ to find the factor. So as a first step, we can pick a random $a\in(1, N)$; we should check $\gcd(a, N)>1$ just in case we got lucky with our first selection of $a$! If it's true, then $\gcd(a,N)$ is already a nontrivial factor and we're done! Also Euler's Theorem requires that $\gcd(a, N) = 1$ so our earlier logic wouldn't apply anyways. Then we can look at the powers $a^b\bmod N$ to find one that's $\equiv 1$.

As a concrete example, let's use $N=21$ and $a=2$ just like above.

<table>
   <tr>
      <td>$b$</td>
      <td>0</td>
      <td>1</td>
      <td>2</td>
      <td>3</td>
      <td>4</td>
      <td>5</td>
      <td>6</td>
      <td>7</td>
      <td>8</td>
   </tr>
   <tr>
      <td>$2^b\bmod N$</td>
      <td>1</td>
      <td>2</td>
      <td>4</td>
      <td>8</td>
      <td>16</td>
      <td>11</td>
      <td>1</td>
      <td>2</td>
      <td>4</td>
   </tr>
</table>

Notice that the cycle repeats after 6 exponents! We define this as the **period** $r$: the smallest positive $r$ such that $a^r\equiv 1\bmod N$. If $r$ is even, then we can substitute that into $x=a^{\frac{r}{2}}$ and get a value of $x$. We should double-check $x\nequiv \pm 1\bmod N$. We only need to check the $-1$ case since if $x\equiv 1$ then $\frac{r}{2}$ would be a smaller period which contradicts the definition of $r$ being the smallest. In our example, we have $r=6$ so $x=2^3=8$ and $8\nequiv \pm 1\bmod 21$ so we can use the $\gcd$ to get a factor of $N=21$: $\gcd(8-1, 21)=\gcd(7,21)=7$ and recover the other factor as $3$. If our $r$ was odd, then we'd simply pick another $a$ and try again! A random $a$ works at least half the time though so we only expect a couple of tries. 

So at this point, we can describe a sketch of Shor's Algorithm that takes in a composite number $N$ and returns its prime factors $p$ and $q$.

1. Pick a random $a\in(1,N)$. If $\gcd(a,N)>1$, then $p=\gcd(a, N)$ and $q=\frac{N}{p}$ and we're done!
2. Find the period $r$ of $a^b\bmod N$.
3. If $r$ is odd, go to Step 1. If $r$ is even, then set $x=a^{\frac{r}{2}}$ and check $x\nequiv -1\bmod N$. If that check fails, go back to Step 1.
4. Compute $p=\gcd(x-1, N)$ and $q=\frac{N}{p}$.

That looks simple enough! At this point, you're probably wondering, "why bother with a quantum computer at all?" So far, we've used a small $N=21$ as the example so we can understand it. But as $N$ grows large, the period grows with it.

<table>
   <tr>
      <td>N</td>
      <td># digits</td>
      <td>r</td>
      <td># digits</td>
   </tr>
   <tr>
      <td>21</td>
      <td>2</td>
      <td>6</td>
      <td>1</td>
   </tr>
   <tr>
      <td>9869</td>
      <td>4</td>
      <td>4830</td>
      <td>4</td>
   </tr>
   <tr>
      <td>209999</td>
      <td>6</td>
      <td>104532</td>
      <td>6</td>
   </tr>
   <tr>
      <td>102608251</td>
      <td>9</td>
      <td>51293996</td>
      <td>8</td>
   </tr>
   <tr>
      <td>10002200057</td>
      <td>11</td>
      <td>5001000018</td>
      <td>10</td>
   </tr>
</table>

In general, $r$ has almost as many digits as $N$ itself! You can try this out by running [period_finding.py](/code/quantum/period_finding.py) (try it with various $a$ and see what happens!). Now while computing each individual $a^b\bmod N$ is cheap, the sheer volume of computations we have to run is staggering. The script simply steps through the powers one at a time but even the smartest cycle detection still takes $\sqrt{r}$ in the best case. A realistic RSA encryption is 2048 bits which means $N$ would have 617 digits and the period would have about 600 digits! Even with the $\sqrt{r}$ cycle detector, that would still be $10^{300}$ steps! Period finding requires us to keep stepping forward until we hit 1 and if a particular value of $a$ doesn't work, then we need to try the entire walk again. All of that for RSA-2048 would take longer than the age of the universe!  

One strategy for period finding comes to mind when we think of the table of $b$ against $2^b\bmod N$ as a 1D periodic signal. Whenever we're dealing with periodicity, the Fourier transform is usually the first tool in our belt.

## Fourier Transform for Period Finding

If you haven't encountered the Fourier transform, it's a way to decompose a time-domain signal like $f(t)$ for $t\in\R$ into a frequency-domain signal commonly denoted as $F(k)$. Specifically, the Discrete Fourier Transform (DFT) takes a discrete time signal $g[x]$ for $x=0,\dots,Q-1$ and transforms it into a discrete frequency signal $G[k]$ for $k=0,\dots,Q-1$.

$$
G[k]=\sum_x e^\frac{-2\pi i~kx}{Q} g[x]
$$

If a signal repeats every $r$ samples, then we'd expect to see spectral peaks at multiples of $\frac{Q}{r}$.

$$
k=s\frac{Q}{r}\text{ where } s=0,\cdots,r-1
$$

Since we don't actually know the period, we just observe these spectral peaks but the spacing tells us the period! This evenly-spaced pattern of peaks looks like a comb! A **comb** is a signal of evenly-spaced spikes and 0 everywhere else; a comb is defined just by its offset and spacing. One interesting property of a comb is that the Fourier transform of a comb is another comb with reciprocal spacing (exactly when $r$ divides $Q$ and approximately otherwise)!

Our sequence $1,2,4,8,16,11,1,\dots$ isn't a comb yet; the values themselves don't matter (modular arithmetic scrambles their magnitudes) but the more important thing is *when* a value repeats. So we can pick one output, e.g., $8=2^3\bmod 21$, and build a comb that marks every $x$ where that value shows up. Let's use the same example of $N=21$, $a=2$, and $Q=512$ samples to build a comb (we'll see why in a little bit).

$$
g[x] = 
\begin{cases}
1 & 2^x\bmod 21 = 8 \\
0 & \text{otherwise}
\end{cases}
$$

Now we can take the DFT on that comb to get $G[k]$. Our comb has its "teeth" at $x=x_0+mr$ where $x_0=3$ is the offset, $r$ is the spacing, and $m=0,\dots,M-1$ counts the spikes with $M$ being the total number of teeth. Since $g[x]$ is 1 on the teeth and 0 everywhere else, we only have to sum over the teeth of the comb. Let's plug that into the DFT.

$$
\begin{align*}
G[k]&=\sum_{m=0}^{M-1}e^{\frac{-2\pi i~k(x_0+mr)}{Q}}\\
&=e^{\frac{-2\pi i~kx_0}{Q}}\sum_{m=0}^{M-1}\left(e^{\frac{-2\pi i~kr}{Q}}\right)^m
\end{align*}
$$

Notice that the offset $x_0$ comes out as a phase in the front. A phase has magnitude 1 so it doesn't change the magnitude at all. We can think of the sum as a geometric series of points on the unit circle. When $\frac{kr}{Q}$ is an integer, every term is 1 and they all add up to $M$. Otherwise, the terms cancel since they point in different directions on the circle. Hence the peaks land at $k=s\frac{Q}{r}$ regardless of the output we picked.

To figure out the spacing, let's divide each $\abs{G[k]}^2$ by the total and list the largest few.

<table>
   <tr>
      <td>k</td>
      <td>Percent contribution</td>
   </tr>
   <tr><td>0  </td><td>16.6%</td></tr>
   <tr><td>85 </td><td>11.4%</td></tr>
   <tr><td>171</td><td>11.4%</td></tr>
   <tr><td>256</td><td>16.6%</td></tr>
   <tr><td>341</td><td>11.4%</td></tr>
   <tr><td>427</td><td>11.4%</td></tr>
</table>

The average spacing is about 85 so we can compute the period as $r=\frac{Q}{\Delta k}=\frac{512}{85.3}\approx 6$. We can check $2^6\equiv 1\bmod{21}$. Notice that the peak heights have different contributions since $\frac{512}{6}$ isn't a whole number so some of the peaks land in between two bins and split their magnitude. Only $k=0$ and $k=256$ land exactly in a bin.

But how many samples do we need? Each peak sits at $\frac{k}{Q}\approx\frac{s}{r}$ (take $k=s\frac{Q}{r}$ and divide both sides by $Q$). Since $r<N$, two different fractions like $\frac{s}{r}$ and $\frac{s'}{r'}$ differ by at least $\frac{1}{rr'}>\frac{1}{N^2}$. For the bins to tell them apart, the bin width $\frac{1}{Q}$ needs to be at least that small so $Q\geq N^2$. This is why we chose $Q=512$: it's the smallest power of 2 above $21^2=441$. However for a 2048-bit $N$, that means $Q\geq 2^{4096}$ which we can't fit into any RAM anyways. So classically, this is an intractable problem but $t$ qubits can hold $2^t$ amplitudes so just a few thousand qubits can hold all $2^{4096}$ amplitudes simultaneously!

## Quantum Fourier Transform for Period Finding

Being able to hold the samples is only half of the problem: we need to perform a Fourier transform on them on a quantum computer. But is it even possible to implement a Fourier transform on a quantum computer? Remember not all algorithms can be directly encoded into a quantum computer. All quantum operations require (i) linearity and (ii) unitarity. As it turns out, the Fourier transform actually does satisfy both! Looking at the definition of $G[k]$, we see that it's a weighted sum of $g[x]$ terms so it's linear. Unitarity for a quantum gate means that the total probability is preserved, i.e., the squared magnitudes must be the same before and after. Parseval's Theorem states that a Fourier transform scales the total energy by $Q$, i.e., $\sum_k\abs{G[k]}^2=Q\sum_x\abs{g[x]}^2$. There's a pesky factor of $Q$ but if we divide the DFT by $\sqrt{Q}$, then we preserve the total exactly and the operation becomes unitary! So the normalized DFT is something we can legally turn into a corresponding quantum version: the **Quantum Fourier Transform (QFT)**.

By convention, the QFT uses $+2\pi i$ in the exponent. For our real-valued comb, flipping the sign just conjugates $G[k]$ so $\abs{G[k]}^2$ and the peaks are unaffected.

$$
G[k]=\frac{1}{\sqrt{Q}}\sum_x e^\frac{2\pi i~kx}{Q} g[x]
$$

So the DFT matrix has entries $(k, x)=\frac{1}{\sqrt{Q}}e^\frac{2\pi i~kx}{Q}$.

Instead of storing the samples in an array, we can store them as amplitudes of a superposition of all inputs. (We'll see how to load a comb of $M$ spikes when we build the circuit.)

$$
\ket{\psi} = \frac{1}{\sqrt{M}}\sum_x g[x]\ket{x}
$$

Then we can define the QFT on a single basis state using the DFT on the amplitudes. 

$$
\text{QFT}\ket{x}=\frac{1}{\sqrt{Q}}\sum_k e^\frac{2\pi i~kx}{Q}\ket{k}
$$

$\text{QFT}\ket{x}$ is column $x$ of the DFT matrix written as a state. Since $\ket{\psi}$ is a sum of basis states, we can apply linearity to get the full QFT.

$$
\begin{align*}
\text{QFT}\ket{\psi}&=\frac{1}{\sqrt{M}}\sum_x g[x] \text{QFT}\ket{x} \\
&=\frac{1}{\sqrt{M}}\sum_x g[x] \frac{1}{\sqrt{Q}}\sum_k e^\frac{2\pi i~kx}{Q}\ket{k} \\
&=\frac{1}{\sqrt{M}}\sum_k \left(\frac{1}{\sqrt{Q}}\sum_x e^{\frac{2\pi i~kx}{Q}} g[x]\right)\ket{k} \\ 
&=\frac{1}{\sqrt{M}}\sum_k G[k]\ket{k}
\end{align*}
$$

The amplitudes are the same as the DFT coefficients! When we go to measure this state, we'll observe just one frequency $k$ with a probability of $\frac{\abs{G[k]}^2}{M}$ which is exactly the percentages in our table from before! This is a huge difference from the classical DFT since we can't see the entire state now. However even one frequency $k$ is useful. With the comb structure, most of the probability lands on a useful $k$. The exception is $k=0\implies s=0$ which doesn't tell us anything; we'd measure again in that case. As we saw, $\frac{k}{Q}\approx\frac{s}{r}$. We can compute the left-hand side with our number of samples $Q$ and measured $k$, but we don't know $s$ or $r$ so we need to find a way to approximate the right-hand side. Again looking at Number Theory, we can use continued fractions to find both $s$ and $r$ in $\frac{s}{r}$ that best approximates our known $\frac{k}{Q}$.

A **continued fraction** is an expression of the form:

$$
y = b_0 + \cfrac{1}{b_1+\cfrac{1}{b_2+\cfrac{1}{b_3+\ddots}}}
$$

Every rational number can be written as a finite continued fraction. To build a continued fraction, we take the fraction, split it into a whole number and remainder, and take the reciprocal of the remainder and repeat. Since we have a rational number, eventually we'll get to a step where the remainder is 0 and we're done! This is the same procedure as Euclid's algorithm so it's classically fast! Let's do an example with $Q=512$ and suppose our measured $k=427$.

<table>
   <tr><td>Fraction</td>         <td>Whole</td><td>Remainder</td>        <td>Reciprocal Remainder</td></tr>
   <tr><td>$\frac{427}{512}$</td><td>0</td>    <td>$\frac{427}{512}$</td><td>$\frac{512}{427}$</td>   </tr>
   <tr><td>$\frac{512}{427}$</td><td>1</td>    <td>$\frac{85}{427}$</td> <td>$\frac{427}{85}$</td>    </tr>
   <tr><td>$\frac{427}{85}$</td> <td>5</td>    <td>$\frac{2}{85}$</td>   <td>$\frac{85}{2}$</td>      </tr>
   <tr><td>$\frac{85}{2}$</td>   <td>42</td>   <td>$\frac{1}{2}$</td>    <td>$\frac{2}{1}$</td>       </tr>
   <tr><td>$\frac{2}{1}$</td>    <td>2</td>    <td>0</td>                <td>-</td>                   </tr>
</table>

One concise way to write a continued fraction is as a list like $[0, 1, 5, 42, 2]$. We can expand that into a fraction.

$$
0 + \cfrac{1}{1+\cfrac{1}{5+\cfrac{1}{42+\cfrac{1}{2}}}}
$$

Cutting off that sequence early leads to **convergents** which are approximations of the given number. For example, the first convergent is simply 0. The second convergent is $0 + \frac{1}{1}=1$. The next convergent is $0+\frac{1}{1+\frac{1}{5}}=\frac{5}{6}$ and so on.

<table>
   <tr><td>Sequence</td>           <td>Convergent</td>        <td>Value</td>   </tr>
   <tr><td>$[0]$</td>              <td>0</td>                 <td>0</td>       </tr>
   <tr><td>$[0, 1]$</td>           <td>1</td>                 <td>1</td>       </tr>
   <tr><td>$[0, 1, 5]$</td>        <td>$\frac{5}{6}$</td>     <td>0.83333</td> </tr>
   <tr><td>$[0, 1, 5, 42]$</td>    <td>$\frac{211}{253}$</td> <td>0.83399</td> </tr>
   <tr><td>$[0, 1, 5, 42, 2]$</td> <td>$\frac{427}{512}$</td> <td>0.83398</td> </tr>
</table>

Each of these is a possible value of $\frac{s}{r}$. Since we know $r < N$, we select the last convergent whose denominator is less than $N$. In our case, that would be the third convergent $\frac{5}{6}$ and so our candidate period is $r=6$. We always check that $2^r\equiv 1\bmod{21}$ and, if $r$ is even, we proceed to the next step.

This strategy of continued fractions and convergents works because of Legendre's Theorem.

**Legendre's Theorem on Continued Fractions**. If a rational number $\frac{s}{r}$ approximates a number $y$ to within $\frac{1}{2r^2}$, then $\frac{s}{r}$ is a convergent of $y$. 

$$
\abs{y - \frac{s}{r}} < \frac{1}{2r^2}
$$

We're applying this exact theorem where $y=\frac{k}{Q}$ in our case. We still need to check the inequality though. For the Fourier transform, the measured $k$ is usually the bin nearest to a peak so $\abs{\frac{k}{Q}-\frac{s}{r}}\leq\frac{1}{2Q}$ and we chose $Q\geq N^2$ and we know $r<N$ so we can substitute both of those.

$$
\frac{1}{2Q} \leq \frac{1}{2N^2} < \frac{1}{2r^2}
$$

Hence Legendre's Theorem applies and $\frac{s}{r}$ is a convergent of $\frac{k}{Q}$. It's important to check $r$ though! Since $s$ is random, it might share a factor with $r$ and the fraction reduces. For example, measuring $k=171$ would give the convergent $\frac{1}{3}$ (really $\frac{2}{6}$) but $2^3\nequiv 1\bmod 21$ so $r=3$ fails the check. In that case, we sample another $k$ but even failed candidates are useful. If we get $r=2$ in another run, we can take the lcm of the two to get the period: $\lcm(3,2) = 6$.

Using continued fractions, we can find the period by sampling from the QFT and use the period to find $p$ and then $q$! Since we're using the QFT, we can also use this for very large $N$ that we couldn't even classically store in memory!

## Shor's Algorithm Recap

Before we translate the algebra into a quantum circuit, let's quickly recap Shor's Algorithm since we have the full picture now with the QFT. Shor's Algorithm starts with a composite number $N=pq$ that we want to decompose into its prime factors $p$ and $q$.

1. Pick a random $a\in(1,N)$. If $\gcd(a,N)>1$, then $p=\gcd(a, N)$ and $q=\frac{N}{p}$ and we're done!
2. Prepare a comb from $a^x\bmod N$, run the QFT, and measure a frequency $k$. Use continued fractions on $\frac{k}{Q}$ to get a candidate period $r$ and check $a^r\equiv 1\bmod N$. If the check fails, measure again. 
3. If $r$ is odd, go to Step 1. If $r$ is even, then set $x=a^{\frac{r}{2}}$ and check $x\nequiv -1\bmod N$. If that check fails, go back to Step 1.
4. Compute $p=\gcd(x-1, N)$ and $q=\frac{N}{p}$.

# Quantum Circuit

We've covered the algebra behind Shor's algorithm and the last step before code implementation is to go from the algebraic representation to quantum gates that we can put together in a circuit. The only quantum part is period finding: preparing the comb and running the QFT. Everything else is classical. Let's start with building the comb before moving to the QFT.

First, we'll need two registers: one input register of $t$ qubits where $Q=2^t\geq N^2$ meaning $t\approx 2n$ where $n$ is the number of bits in $N$. This is the register that we'll initialize with the comb and act the QFT on. We also need an output register of $n$ qubits for holding values $\bmod N$. We initialize the combined input and output state in the form $\ket{0}\otimes\ket{1}$. We use $\ket{1}$ for the output register because it's the multiplicative identity and we can multiply $a$s into it to build up $a^x$. The first thing we need to do is take an even superposition over all input states.

$$
\frac{1}{\sqrt{Q}}\sum_x\ket{x}\ket{1}
$$

Now to construct the comb, we need a modular exponentiation operator.

$$
U: \ket{x}\ket{y}\mapsto \ket{x}\ket{y\cdot a^x\bmod N}
$$

Since $\gcd(a, N)=1$, multiplying by $a^x$ just shuffles the values $0,\dots, N-1$ around (and leaves unused values $\geq N$ alone) so $U$ is a permutation and therefore unitary. We'll circle back to that operator in a moment but assuming we have it, we apply it to the entire input in superposition and compute the modular exponentiation sequence all at once. As an example, let's use $Q=512$, $N=21$, and $a=2$ again.

$$
\frac{1}{\sqrt{Q}}\left(\ket{0}\ket{1} + \ket{1}\ket{2} + \ket{2}\ket{4} + \ket{3}\ket{8} + \ket{4}\ket{16} + \ket{5}\ket{11} + \ket{6}\ket{1} + \cdots\right)
$$

We can regroup the terms using the result since the cycle repeats.

$$
\frac{1}{\sqrt{Q}}\left[\left(\ket{0}+\ket{6}+\cdots\right)\ket{1} + \left(\ket{1}+\ket{7}+\cdots\right)\ket{2} + \cdots + \left(\ket{5}+\ket{11}+\cdots\right)\ket{11}\right]
$$

We've now entangled the registers: each comb in the input maps to one value in the output. If we measure the output register and get, say, 8, then the input collapses to a single comb $\ket{3}+\ket{9}+\ket{15}+\cdots$, scaled by $\frac{1}{\sqrt{M}}$. That's exactly the comb we built by hand in the Fourier section and the $\ket{\psi}$ we gave to the QFT! We don't get to choose which comb we get, but the offset only contributes a phase so the peaks are the same for all combs. Practically, we don't even need to measure the output register since the QFT on the input produces the same results.

Going back to constructing $U$, the naive approach is to multiply by $a$, $x$ times but $x$ can be as large as $2^t$ so that's an exponential number of gates. Instead, we can use the binary representation of $x$. With $t$ qubits, any $x$ is a sequence of bits $x=x_1\cdots x_t$ where $x=x_1 2^{t-1} + x_2 2^{t-2}+\cdots + x_t 2^0=\sum_{\ell=1}^t x_\ell 2^{t-\ell}$. Plugging that into the exponent turns it into a product.

$$
a^x = a^{\sum_\ell x_\ell 2^{t-\ell}}=\prod_{\ell=1}^t\left(a^{2^{t-\ell}}\right)^{x_\ell}
$$

Each $x_\ell\in\\{0,1\\}$ so each factor either multiplies by $a^{2^{t-\ell}}$ or does nothing. That sounds like a controlled multiplication where the input qubit $x_\ell$ controls whether we multiply the output register by $a^{2^{t-\ell}}\bmod N$ or not. We compute the constants $a^{2^j}\bmod N$ classically ahead of time by repeatedly squaring, e.g., $a^2=a\cdot a$, $a^4=a^2\cdot a^2$, with one modular multiplication each. Instead of $2^t$ multiplications, we only need $t$ controlled multiplications.

In the code, we'll cheat a little since, for small $N$, we can classically compute the "multiply the output register by $a^{2^{t-\ell}}\bmod N$" and give it to Qiskit as a permutation matrix. For a real quantum computer and a large $N$, we can't do that since it scales exponentially. Instead, we'd take the more involved, but scalable route and build the multiplication out of quantum adders which is where the extra time complexity comes from. 

With the comb loaded into the input register, we can get to the QFT itself. Let's start with the QFT applied on a single basis state $\ket{x}$.

$$
\text{QFT}\ket{x} = \frac{1}{\sqrt{Q}}\sum_k e^{\frac{2\pi i~kx}{Q}}\ket{k}
$$

The only part that depends on $k$ is the $\frac{kx}{Q}$ part of the exponent. We can decompose $k=k_1\cdots k_t$ and use $Q=2^t$.

$$
\begin{align*}
\frac{kx}{Q} &= \frac{\sum_\ell k_\ell 2^{t-\ell} x}{2^t} \\
&= \sum_{\ell} k_\ell 2^{-\ell} x \\
&= \sum_{\ell} \frac{k_\ell x}{2^\ell}
\end{align*}
$$

Let's put this back into the exponent.

$$
\exp\left(\frac{2\pi i~kx}{Q}\right) = \exp\left(2\pi i \sum_{\ell}\frac{k_\ell x}{2^\ell}\right)
$$

We can use the property that the exponential of a sum is the product of exponentials and move the sum out of the exponent and into a product outside of it.

$$
\exp\left(2\pi i \sum_{\ell}\frac{k_\ell x}{2^\ell}\right) = \prod_{\ell} \exp\left(\frac{2\pi i~k_\ell x}{2^\ell}\right)
$$

A basis state $\ket{k}$ is the tensor product of its bits $\ket{k_1}\otimes\cdots\otimes\ket{k_t}$ and summing over every $k$ is equivalent to summing each bit over $\\{0, 1\\}$ independently. Splitting $\frac{1}{\sqrt{Q}}=\prod_\ell \frac{1}{\sqrt{2}}$ as well, the sum of products becomes a product of sums.

$$
\text{QFT}\ket{x}=\bigotimes_{\ell=1}^t\frac{1}{\sqrt{2}}\sum_{k_\ell\in\{0,1\}}e^{\frac{2\pi ik_\ell x}{2^\ell}}\ket{k_\ell}
$$

Each inner sum has two terms $k_\ell =0$ and $k_\ell =1$.

$$
\frac{1}{\sqrt{2}}\sum_{k_\ell\in\{0,1\}}e^{\frac{2\pi ik_\ell x}{2^\ell}}\ket{k_\ell}=\frac{1}{\sqrt{2}}\left(\ket{0}+e^{\frac{2\pi i x}{2^\ell}}\ket{1}\right)
$$

We can substitute that in.

$$
\text{QFT}\ket{x} = \bigotimes_{\ell=1}^t\frac{1}{\sqrt{2}}\left(\ket{0} + e^{\frac{2\pi ix}{2^\ell}}\ket{1}\right)
$$

Note that the form is $\ket{0} + \text{phase}\ket{1}$ so there's no entanglement between any of the $k_\ell$ which means we can build $\text{QFT}\ket{x}$ one qubit at a time. We just need to be careful of the bit order. Since $e^{2\pi i}=1$, any whole-number part of $\frac{x}{2^\ell}$ drops out so factor $\ell$ depends only on the last $\ell$ bits of $x$. Writing that in binary fraction notation $0.x_1x_2\cdots=\frac{x_1}{2}+\frac{x_2}{4}+\cdots$, we get the following:

$$
e^{\frac{2\pi i x}{2^\ell}} = e^{2\pi i\,0.x_{t-\ell+1}\cdots x_t}
$$

So the first output bit $\ell=1$ depends only on $x_t$ and the last $\ell=t$ depends on every bit of $x$. When we build the circuit, the phase that depends on every bit naturally ends up on qubit 1 which is the opposite end. Hence we need to either swap at the end or read out in reversed order.

Ok let's start building. On qubit $j$, $H$ produces the phase $e^{2\pi i \,0.x_j}=(-1)^{x_j}$. In other words, $H$ either adds a phase of 0 or $\pi$ to $\ket{1}$.

$$
R_m = \text{diag}\left(1, e^{\frac{2\pi i}{2^m}}\right)
$$

This $R_m$ rotates $\ket{1}$ by $\frac{\pi}{2^{m-1}}$. Notice that $R_1$ is a phase of $\pi$ which is the same phase $H$ gives us from $x_j$. $R_2$ is $\frac{\pi}{2}$. To add bit $x_{j+m-1}$ as the $m$-th digit of the fraction, we control $R_m$ on qubit $j+m-1$ which adds the phase:

$$
e^{\frac{2\pi i x_{j+m-1}}{2^m}}
$$

So for qubit $j$, we apply the following recipe to figure out its phase.

1. Apply $H$ to get $e^{2\pi i\, 0.x_j}$.
2. Apply $R_2$ controlled by qubit $j+1$ to add $\frac{x_{j+1}}{4}$ to the fraction.
3. Apply $R_3$ controlled by qubit $j+2$ to add $\frac{x_{j+2}}{8}$ to the fraction.
4. Continue up to $R_{t-j+1}$ controlled by qubit $t$.

That leaves qubit $j$ in $\frac{1}{\sqrt{2}}\left(\ket{0}+e^{2\pi i\,0.x_jx_{j+1}\cdots x_t}\ket{1}\right)$ which is exactly factor $\ell=t-j+1$.

Let's actually try this out for $t=2$ and $Q=2^t=4$ and check that the amplitudes of the QFT match that of the DFT.

<table>
<tr><td>Step</td><td>Gate</td><td>Target</td><td>Control</td></tr>
<tr><td>1</td>   <td>$H$</td>   <td>$q_1$</td> <td></td>       </tr>
<tr><td>2</td>   <td>$R_2$</td> <td>$q_1$</td> <td>$q_2$</td>  </tr>
<tr><td>3</td>   <td>$H$</td>   <td>$q_2$</td> <td></td>       </tr>
</table>

Now let's run each basis state $q=q_1q_2$ through it and look at the amplitudes (dropping the $\frac{1}{2}$ normalization). We're adding the $\text{SWAP}$ step so the amplitudes match the DFT. In the last step, we read off the amplitudes of $k=0,1,2,3$ from the $\ket{00}$ and so on states.

<table>
<tr><td>$q~(q_1q_2)$</td><td>$q_1: R_2H$</td><td>$q_2:H$</td><td>$\text{SWAP}: (q_1,q_2)$</td><td>Amplitudes</td></tr>
<tr>
   <td>0 (00)</td>
   <td>$\ket{0}+\ket{1}\to\ket{0}+\ket{1}$</td>
   <td>$\ket{0}+\ket{1}$</td>
   <td>$(\ket{0}+\ket{1})(\ket{0}+\ket{1})$</td>
   <td>$[1, 1, 1, 1]$</td>
</tr>
<tr>
   <td>1 (01)</td>
   <td>$\ket{0}+\ket{1}\to\ket{0}+i\ket{1}$</td>
   <td>$\ket{0}-\ket{1}$</td>
   <td>$(\ket{0}-\ket{1})(\ket{0}+i\ket{1})$</td>
   <td>$[1, i, -1, -i]$</td>
</tr>
<tr>
   <td>2 (10)</td>
   <td>$\ket{0}-\ket{1}\to\ket{0}-\ket{1}$</td>
   <td>$\ket{0}+\ket{1}$</td>
   <td>$(\ket{0}+\ket{1})(\ket{0}-\ket{1})$</td>
   <td>$[1, -1, 1, -1]$</td>
</tr>
<tr>
   <td>3 (11)</td>
   <td>$\ket{0}-\ket{1}\to\ket{0}-i\ket{1}$</td>
   <td>$\ket{0}-\ket{1}$</td>
   <td>$(\ket{0}-\ket{1})(\ket{0}-i\ket{1})$</td>
   <td>$[1, -i, -1, i]$</td>
</tr>
</table>

Each row is exactly column $x=q$ of the DFT matrix $e^{\frac{2\pi ikx}{4}}$ as we predicted! Now that we've checked the small case, we can write out the pattern for any $t$. Each qubit gets a Hadamard and then one controlled rotation for every qubit after it.

<table>
<tr><td>Qubit</td>    <td>Gates</td></tr>
<tr><td>1</td>        <td>$H, R_2,\dots, R_t$ controlled on qubits $2,\dots,t$</td></tr>
<tr><td>2</td>        <td>$H, R_2,\dots, R_{t-1}$ controlled on qubits $3,\dots,t$</td></tr>
<tr><td>$\vdots$</td> <td>$\vdots$</td></tr>
<tr><td>$t-1$</td>    <td>$H, R_2$ controlled on qubit $t$</td></tr>
<tr><td>$t$</td>      <td>$H$</td></tr>
</table>

Then we add swaps at the end. We'll see in the code that this pattern means we can programmatically construct this.

Now that we've seen Shor's algorithm with all gates, we can compute the overall gate count. Remember $n$ is the number of bits needed to represent $N$. First, we take all inputs through a Hadamard which takes $\mathcal{O}(n)$ operations. The modular exponentiation to build the comb is next. Each controlled modular multiplication of $n$-bit numbers takes $\mathcal{O}(n^2)$ gates using the same grade-school multiplication we'd do by hand and we need $t\approx 2n$ of them so modular exponentiation is $\mathcal{O}(n^3)$. The QFT takes $\frac{t(t+1)}{2}$ gates which is $\mathcal{O}(n^2)$. Continued fractions and Euclid's algorithm for $\gcd$ take $\mathcal{O}(n^3)$. So overall, we see that Shor's algorithm takes $\mathcal{O}(n^3)$ and since a random $a$ works at least half the time, we expect only a constant number of repetitions so it really is a polynomial-time algorithm for prime factorization!

Before we get to the code, let's quickly recap the quantum parts of Shor's algorithm. We start with an input register in $\ket{0}$ and an output register in $\ket{1}$.

1. $H$ each input qubit to get an even superposition.
2. Perform controlled multiplication by $a^{2^{t-\ell}}\bmod N$ controlled by input qubit $x_\ell$ to create the superposition of combs.
3. Run the QFT on the input register and swap the qubit order.
4. Measure the input register to get a specific frequency $k\approx s\frac{Q}{r}$.

Then we use classical computing to find the candidate period using continued fractions and so on.

# Code Implementation

The full code is in [shors_algorithm](/code/quantum/shors_algorithm.py) so I'll provide commentary on that sample. Remember we run circuits on Qiskit's simulator and fix the seed so we see the same output.

```python
# seeded so the output is the same every run
SEED = 42
random.seed(SEED)
sampler = StatevectorSampler(seed=np.random.default_rng(SEED))
```

Now let's step through it starting with the `main`. We define our $N=21$ and start with visualizing an example circuit for the QFT with $t=4$ qubits.

```python
def main() -> None:
    N = 21

    t = 4
    print(f"QFT on {t} qubits")
    print(qft(t).draw(output="text", justify="none", fold=-1))
```
```
QFT on 4 qubits
                                                                          ┌───┐      
q_0: ────────────────────────■──────────────────────■─────────────■───────┤ H ├─X────
                             │                      │       ┌───┐ │P(π/2) └───┘ │    
q_1: ───────────────■────────┼─────────────■────────┼───────┤ H ├─■─────────────┼──X─
                    │        │       ┌───┐ │P(π/2)  │P(π/4) └───┘               │  │ 
q_2: ──────■────────┼────────┼───────┤ H ├─■────────■───────────────────────────┼──X─
     ┌───┐ │P(π/2)  │P(π/4)  │P(π/8) └───┘                                      │    
q_3: ┤ H ├─■────────■────────■──────────────────────────────────────────────────X────
     └───┘                                                                           
```

Now we see the pattern from earlier! Qiskit numbers qubits from 0 starting at the least significant qubit so qubit 1 is Qiskit's `q_3` and qubit 4 is Qiskit's `q_0`. We start with `q_3` and apply a Hadamard, then controlled rotations of decreasing size controlled on the less significant qubits `q_2`, `q_1`, and `q_0`. We repeat for the other qubits with one fewer rotation each time until we get to `q_0` which is the least significant qubit. There we just apply a Hadamard. Finally, we apply the swaps.

The next part shows the period finding circuit given a specific value of $a$ and $N$.

```python
def main() -> None:
   ...
   a = 2
   qc = period_finding_circuit(a, N)
   print(f"\nPeriod finding circuit for N = {N}, a = {a}")
   print(qc.draw(output="text", fold=-1))
```
```
Period finding circuit for N = 21, a = 2
     ┌───┐                                                                                                                                                                ┌──────┐┌─┐                        
x_0: ┤ H ├────────■───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤0     ├┤M├────────────────────────
     ├───┤        │                                                                                                                                                       │      │└╥┘┌─┐                     
x_1: ┤ H ├────────┼────────────────■──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤1     ├─╫─┤M├─────────────────────
     ├───┤        │                │                                                                                                                                      │      │ ║ └╥┘┌─┐                  
x_2: ┤ H ├────────┼────────────────┼────────────────■─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤2     ├─╫──╫─┤M├──────────────────
     ├───┤        │                │                │                                                                                                                     │      │ ║  ║ └╥┘┌─┐               
x_3: ┤ H ├────────┼────────────────┼────────────────┼────────────────■────────────────────────────────────────────────────────────────────────────────────────────────────┤3     ├─╫──╫──╫─┤M├───────────────
     ├───┤        │                │                │                │                                                                                                    │      │ ║  ║  ║ └╥┘┌─┐            
x_4: ┤ H ├────────┼────────────────┼────────────────┼────────────────┼────────────────■───────────────────────────────────────────────────────────────────────────────────┤4 QFT ├─╫──╫──╫──╫─┤M├────────────
     ├───┤        │                │                │                │                │                                                                                   │      │ ║  ║  ║  ║ └╥┘┌─┐         
x_5: ┤ H ├────────┼────────────────┼────────────────┼────────────────┼────────────────┼─────────────────■─────────────────────────────────────────────────────────────────┤5     ├─╫──╫──╫──╫──╫─┤M├─────────
     ├───┤        │                │                │                │                │                 │                                                                 │      │ ║  ║  ║  ║  ║ └╥┘┌─┐      
x_6: ┤ H ├────────┼────────────────┼────────────────┼────────────────┼────────────────┼─────────────────┼─────────────────■───────────────────────────────────────────────┤6     ├─╫──╫──╫──╫──╫──╫─┤M├──────
     ├───┤        │                │                │                │                │                 │                 │                                               │      │ ║  ║  ║  ║  ║  ║ └╥┘┌─┐   
x_7: ┤ H ├────────┼────────────────┼────────────────┼────────────────┼────────────────┼─────────────────┼─────────────────┼──────────────────■────────────────────────────┤7     ├─╫──╫──╫──╫──╫──╫──╫─┤M├───
     ├───┤        │                │                │                │                │                 │                 │                  │                            │      │ ║  ║  ║  ║  ║  ║  ║ └╥┘┌─┐
x_8: ┤ H ├────────┼────────────────┼────────────────┼────────────────┼────────────────┼─────────────────┼─────────────────┼──────────────────┼──────────────────■─────────┤8     ├─╫──╫──╫──╫──╫──╫──╫──╫─┤M├
     ├───┤┌───────┴───────┐┌───────┴───────┐┌───────┴───────┐┌───────┴───────┐┌───────┴────────┐┌───────┴────────┐┌───────┴────────┐┌────────┴────────┐┌────────┴────────┐└──────┘ ║  ║  ║  ║  ║  ║  ║  ║ └╥┘
y_0: ┤ X ├┤0              ├┤0              ├┤0              ├┤0              ├┤0               ├┤0               ├┤0               ├┤0                ├┤0                ├─────────╫──╫──╫──╫──╫──╫──╫──╫──╫─
     └───┘│               ││               ││               ││               ││                ││                ││                ││                 ││                 │         ║  ║  ║  ║  ║  ║  ║  ║  ║ 
y_1: ─────┤1              ├┤1              ├┤1              ├┤1              ├┤1               ├┤1               ├┤1               ├┤1                ├┤1                ├─────────╫──╫──╫──╫──╫──╫──╫──╫──╫─
          │               ││               ││               ││               ││                ││                ││                ││                 ││                 │         ║  ║  ║  ║  ║  ║  ║  ║  ║ 
y_2: ─────┤2 y*2^1 mod 21 ├┤2 y*2^2 mod 21 ├┤2 y*2^4 mod 21 ├┤2 y*2^8 mod 21 ├┤2 y*2^16 mod 21 ├┤2 y*2^32 mod 21 ├┤2 y*2^64 mod 21 ├┤2 y*2^128 mod 21 ├┤2 y*2^256 mod 21 ├─────────╫──╫──╫──╫──╫──╫──╫──╫──╫─
          │               ││               ││               ││               ││                ││                ││                ││                 ││                 │         ║  ║  ║  ║  ║  ║  ║  ║  ║ 
y_3: ─────┤3              ├┤3              ├┤3              ├┤3              ├┤3               ├┤3               ├┤3               ├┤3                ├┤3                ├─────────╫──╫──╫──╫──╫──╫──╫──╫──╫─
          │               ││               ││               ││               ││                ││                ││                ││                 ││                 │         ║  ║  ║  ║  ║  ║  ║  ║  ║ 
y_4: ─────┤4              ├┤4              ├┤4              ├┤4              ├┤4               ├┤4               ├┤4               ├┤4                ├┤4                ├─────────╫──╫──╫──╫──╫──╫──╫──╫──╫─
          └───────────────┘└───────────────┘└───────────────┘└───────────────┘└────────────────┘└────────────────┘└────────────────┘└─────────────────┘└─────────────────┘         ║  ║  ║  ║  ║  ║  ║  ║  ║ 
k: 9/══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╩══╩══╩══╩══╩══╩══╩══╩══╩═
                                                                                                                                                                                   0  1  2  3  4  5  6  7  8 

```

This shows the modular exponentiation that sets up the comb. We take a Hadamard over the input register to put it into an even superposition and we turn the output register into $\ket{1}$ with an X gate. Then we apply our controlled multiplications that map $\ket{y}\rightarrow\ket{cy\bmod N}$. Each block multiplies the output register $y$ by $a^{2^i}\bmod N$ controlled on qubit $x_i$ (this is the same $a^{2^{t-\ell}}$ from earlier but using Qiskit's numbering $i=t-\ell$). The constants are repeated squares of our $a=2$. At the end, the QFT is just a block that we apply to the comb and finally measure into the classical register.

Next we run that circuit 4096 times and look at the distribution of frequencies.

```python
def main() -> None:
   ...
   shots = 4096
   job = sampler.run([qc], shots=shots)
   result = job.result()[0]
   counts = result.data.k.get_counts()
   Q = 2**qc.num_clbits
   print(f"\nMost common k ({shots} shots), expect peaks near multiples of Q/r where Q={Q}")
   for bits, count in Counter(counts).most_common(6):
      print(f"  k = {int(bits, 2)}: {100 * count / shots:.1f}%")

```
```
Most common k (4096 shots), expect peaks near multiples of Q/r where Q=512
  k = 0: 17.2%
  k = 256: 16.4%
  k = 171: 11.6%
  k = 85: 11.5%
  k = 427: 11.3%
  k = 341: 10.8%
```

This matches our expectations! Recall we calculated that $k=0,256$ should appear 16.6% of the time and $k=85,171,341,427$ about 11.4% of the time each. These percentages don't match exactly since we took only 4096 samples.

Finally we run Shor's Algorithm!

```python
def main() -> None:
   ...
   print(f"\nFactoring N = {N}\n")
   p, q = shors(N)
   print(f"\n{N} = {p} * {q}")
```
```
Factoring N = 21

a = 5
	measured k = 256, so k/Q = 256/512 gives r = 2, lcm so far = 2
	5^2 mod 21 is not 1, so measure again
	measured k = 256, so k/Q = 256/512 gives r = 2, lcm so far = 2
	5^2 mod 21 is not 1, so measure again
	measured k = 341, so k/Q = 341/512 gives r = 3, lcm so far = 6
	period r = 6
	x = 5^3 = 20 mod 21, so try another a
a = 2
	measured k = 427, so k/Q = 427/512 gives r = 6, lcm so far = 6
	period r = 6
	x = 2^3 mod 21 = 8, so gcd(8 - 1, 21) = 7

21 = 7 * 3
```

This prints some of the details of the algorithm. We first try $a=5$ and measure $k=256$ twice which gives $r=2$ and fails the $a^r\equiv 1\bmod N$ check. Then $k=341$ gives $r=3$ and $\lcm(2,3)=6$ passes but $x=5^3\equiv -1\bmod 21$ so we have to try another $a$. With $a=2$, we find the same period $r=6$ from a single measurement and $x=2^3=8$ passes so we take the $\gcd$ and we're done!

Ok now let's go through the details. First, let's define our QFT.

```python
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
```

Remember the convention: since Qiskit's last qubit is the most significant, we loop over the targets in reverse. Each target gets a Hadamard and then a controlled phase from each less significant qubit with smaller and smaller rotations. When we get to the least significant qubit, the inner loop is empty so it just gets the Hadamard before it. Finally, we swap the ordering.

The next part is building the controlled multiplication gate.

```python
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
```

This is the part where we cheat and create a $2^n\times 2^n$ permutation matrix. Practically, this is exponential in $n$ and won't scale but, for the sake of learning, it's much easier to understand than building a large circuit of quantum adders. One other important consideration: $n$ qubits can hold values in the interval $[N, 2^n)$ that never show up $\bmod N$ so we map those entries to themselves (i.e., identity) so the entire matrix is still a valid permutation matrix.

Now we get to the period finding circuit including the QFT.

```python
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
```

We create our input and output registers and a classical register to store our measured $k$. Remember the input is initialized to $\ket{0}$ and then put in an even superposition while the output register is initialized to $\ket{1}$ which we do with an X gate. Then we set up our comb using our controlled multiplies from earlier and using repeated squaring to save computations. Finally we apply the QFT on the comb and measure the input register to get our measured $k$!

For the full period finding algorithm, we'll need some helper functions for computing the list of continued fractions and then truncating that list to get the convergents.

```python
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
```

The first function is the same whole part, remainder, and reciprocal loop we did by hand for $\frac{427}{512}$. The second function cuts off the list after each term and rebuilds the fraction from the inside out. Now we can build the full period finding algorithm including the circuit and convergents finding.

```python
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
```

Our first step is using the circuit to sample a $k$ (skipping $k=0$ since it tells us nothing about $r$). Then we find the last convergent of $\frac{k}{Q}$ whose denominator is less than $N$. One trick we use to not waste computations is to keep a running $\lcm$ of our guesses since each one might only be a divisor of the period. Occasionally we measure a $k$ away from the peaks and get a wrong guess. The period is always less than $N$ so if the $\lcm$ reaches $N$, we start over from the current guess. Finally we return the period if $a^r\equiv 1\bmod N$ and measure again if not.

The final part is assembling all of these building blocks into the full Shor's Algorithm!

```python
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
```

We pick our random $a$ and quickly check if we got lucky. Then we try to find a period given our $a$. If our period is odd, then we try again. If it's even, we compute $x=a^\frac{r}{2}\bmod N$ and make sure it's not 1 or $N-1$. Earlier we said $x\equiv 1$ can't happen but that assumed $r$ was the smallest period. A measurement away from the peaks can give us a multiple of it so we check both. If $x$ passes, Congruence of Squares gives us one factor and we divide to get the other one!

Try using $N=15,33,35$! Stick to products of two odd primes. Just be aware that running this on a classical computer scales horribly since we're using Qiskit's simulator. $N=35$ only needs 3 more qubits but takes about 30s on my M5 Pro MacBook.

# Conclusion

Going beyond Grover's Algorithm, we discussed the most famous quantum algorithm: Shor's Algorithm for factoring large numbers. We started with an overview of RSA encryption and how its premise is that large numbers are difficult to factor. From there, we derived Shor's Algorithm using Congruence of Squares as the fundamental Number Theory theorem. Hence we wanted to find a special $x$ and Euler's Theorem turned that into finding the period of $a^x\bmod N$. We saw the Fourier Transform as a tool to help us find that period. The classical version required an intractable number of samples so we extended it into the Quantum Fourier Transform to need only $t$ qubits instead. Measuring it gives us a single frequency, and applying continued fractions recovers the period so we can figure out the factors. Finally, we turned all of that algebra into quantum gates that we could implement in Qiskit! Like with Grover's Algorithm, the most challenging part was structuring the problem in a way that a quantum computer could solve it more efficiently than a classical computer.

So is RSA broken with quantum computers today? Nope, not yet. With our circuit, a 2048-bit $N$ would need over 6,000 error-free logical qubits. Today's qubits are noisy so each error-corrected logical qubit has to be built out of many physical ones. But it's only a matter of time and post-quantum cryptography is becoming more and more recommended!

While I haven't decided if this is the last quantum post (probably not!), I hope this article helped demystify the logic and construction behind Shor's Algorithm 🙂
