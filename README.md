# Lyapendulum — double-pendulum chaos, measured properly

A validated Python toolkit for double-pendulum chaos: full Lyapunov
spectrum with uncertainty estimates, an interactive twin-fan demo,
and reproducible tests.

Many double pendulum projects only show an animation. This project does
more. It checks the equations of motion, the Jacobian, and the Hamiltonian
form. Then it computes the full Lyapunov spectrum with the Benettin QR
method, and it gives an error estimate for the result.

I started this on a free day. I wanted to try a physics experiment in
code. I read a little, and I found the double pendulum. It looked simple,
but also very strange. So I kept working on it. In the end, I did not
only want a nice animation. I wanted a number I could trust. This code
is the result, and the GIF below shows the chaos it measures.

![64 twin pendulums diverging](docs/twin_fan.gif)

*64 pendulums start almost in the same place. The small difference
between neighbours is only $10^{-6}$ rad. At first they move together.
Then they separate. This is chaos. The measured rate of separation is
$\lambda_1 = 0.94 \pm 0.02\ \mathrm{s^{-1}}$. You can also try the
interactive version in [`examples/twin_fan.html`](examples/twin_fan.html).*

## Main result

I use equal masses and lengths ($m_1=m_2=l_1=l_2=1$, $g=9.81$). The
pendulum starts from rest at $\theta_1=120^\circ$ and
$\theta_2=-10^\circ$. The full Lyapunov spectrum is about

$$\lambda \approx (0.943,\ 0.001,\ -0.001,\ -0.943)\ \mathrm{s^{-1}}$$

This comes from 2000 s of simulation after a 50 s transient. The honest
way to write the largest exponent is

$$\lambda_1 = 0.94 \pm 0.02\ \mathrm{s^{-1}}$$

The $\pm 0.02$ is not from computer error. It is from the statistics of
a finite simulation time. Two different methods, batch means and block
bootstrap, give almost the same error, about 0.017 to 0.021. To get an
error of $\pm 0.005$, I would need about $2\times10^4$ s of simulation.
I also ran the same calculation on two different machines, and the
results agreed inside this error.

![Convergence](docs/convergence.png)

## Why can you trust the numbers?

I check every part of the code in a different way:

| Part | Check | Result |
|---|---|---|
| Equations of motion | $\nabla E \cdot f(y) = 0$ and the mass-matrix determinant rule | pass |
| Analytic Jacobian | complex-step and central differences, 200 random states | error $\sim10^{-15}$ |
| Normal modes | closed form $\omega_\pm^2=(2\pm\sqrt2)g/l$ | 2.3972, 5.7874 rad/s |
| Canonical form | $J^T\Omega+\Omega J=0$, $H=E$, short trajectory test | error $\sim10^{-16}$ |
| QR spectrum code | Lorenz system and harmonic oscillator | pass |
| Sum of exponents | determinant rule $\sum\hat\lambda_i=-(1/T)\ln[\det M(q_T)/\det M(q_0)]$ | residual $\sim10^{-15}$ |
| Error tools | AR(1) test series with known variance | pass |

One honest note: in a finite time, the exponents do not pair exactly,
and the two middle exponents are not exactly zero. This is normal. The
code shows these small errors. It does not hide them or force them to
zero.

## Install

```bash
git clone https://github.com/abdullah1-code/lyapendulum.git
cd lyapendulum
pip install -e .
```

## Quick start

```python
import numpy as np
from lyapendulum import PendulumParams, lyapunov_spectrum, simulate

params = PendulumParams(m1=1.0, m2=1.0, l1=1.0, l2=1.0)
state0 = np.array([np.radians(120.0), np.radians(-10.0), 0.0, 0.0])

simulation = simulate(state0, params)
print(simulation.normalized_energy_drift)

result = lyapunov_spectrum(
    state0, params,
    transient_time=50.0,
    accumulation_time=2000.0,
    qr_interval=0.5,
)
print(result.exponents)
print(result.pairing_residuals, result.sum_rule_residual)
```

The 2000 s run takes a few minutes. A shorter run is faster and good
for a first test, but the result will move more. At 200 s, $\lambda_1$
can change by a few hundredths just from finite-time statistics.

## Project layout

```text
src/lyapendulum/
    params.py       parameters and input checks
    dynamics.py     equations of motion, energy, simulation
    jacobian.py     analytic Jacobian and normal modes
    hamiltonian.py  canonical (q, p) and scaled coordinates
    lyapunov.py     Benettin QR full spectrum
    uncertainty.py  convergence, batch means, block bootstrap
tests/              pytest tests (25 tests)
notebooks/demo.ipynb
examples/
docs/
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Limits of this project

- The solver is DOP853. It is accurate, but it is not symplectic. So I
  watch the energy drift and the structure errors in every run. I do
  not just assume they are small.
- The exponents belong to this one chaotic trajectory. At the same
  energy, a different start can give a different spectrum.
- I did not find a published $\lambda_1$ for this exact start and
  energy. So I cannot compare with a table. The trust here comes from
  the checks above, the test systems, and runs on two machines.

## References

- Benettin, Galgani, Giorgilli & Strelcyn (1980), Lyapunov characteristic
  exponents for smooth dynamical systems.
- Geist, Parlitz & Lauterborn (1990), Comparison of different methods
  for computing Lyapunov exponents.
- Christiansen & Rugh (1997), Computing Lyapunov spectra with continuous
  Gram-Schmidt orthonormalization.
- Skokos (2010), The Lyapunov Characteristic Exponents: Theory and
  Applications.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
