# Undamped spring-chain data and forecast oracle

Four identical point masses are connected by five identical springs between two fixed walls. Only displacement is observed. In normal coordinates each mode obeys the undamped harmonic-oscillator equation. The orthonormal displacement matrix has entries \(\Phi_{jk}=\sqrt{2/5}\sin(jk\pi/5)\), and \(f_k=\sin(k\pi/10)/\sin(\pi/10)\) cycles per slowest period. The four frequencies are approximately 1.000, 1.902, 2.618 and 3.078. The generator evaluates these solutions analytically at each physical timestamp. [Normal-mode derivation](https://www.physics.purdue.edu/~jones105/phys42200_Spring2015/notes/Phys42200_Lecture16.pdf)

Each trajectory starts with eight independent standard normal sine and cosine coefficients. For mode \(k\), its displacement is \(a_k\cos(2\pi f_k t)+b_k\sin(2\pi f_k t)\). Every clean position has unit marginal variance. Each of the 64 equal subintervals of \([-3,0)\) supplies one uniformly sampled observation time. At each time two of the four masses are chosen uniformly without replacement, independently of time, phase and noise. The measured displacements have independent Gaussian noise with standard deviation 0.1. All other inputs contain zero and have mask zero. The forecasting origin is time zero. Predictions receive the observed prefix, its mask, the physical timestamps and the requested future times.

`load_split("train")` and `load_split("validation")` return 384 and 96 independent trajectories with 32 clean targets per mass over \((0,1]\). `load_split("test")` returns 256 independent trajectories on the same query grid extended to time four. Training, validation and test generation use separate deterministic seeds. Time, mask, observation-noise and initial-state draws have separate random streams within each split. The returned dictionary contains CPU float32 tensors `x`, `x_mask`, `x_mark`, `y_mark` and `y`. Target `y` supplies the training loss and evaluation metrics. Prediction receives prefix data and query times. [Protocol](protocol.json) · [Generator](data.py)

## Oracle and reference predictions

Write the noisy observed scalars as \(x=Az+\epsilon\), where \(z\) stacks four cosine and four sine coefficients and the rows of \(A\) use the observed masses and timestamps. With measurement variance \(r=0.01\), the posterior covariance and mean are
\[
 V=(I+A^\top A/r)^{-1},\qquad \mu=VA^\top x/r .
\]
For the four clean future mass positions at time \(t\), let \(B(t)\) map \(z\) to those positions. Their oracle prediction is \(B(t)\mu\), and their conditional covariance is \(B(t)VB(t)^\top\). The trace divided by four gives the minimum expected mean squared error over the four masses, conditioned on the trajectory's observation design. The experiment averages that quantity over the realized test schedules and queries in each lead band. Empirical MSE scores the oracle predictions against the actual sampled clean targets. These two oracle scores can differ on a finite test set. For any prefix-based predictor \(g(t)\), its conditional excess expected clean MSE over the oracle is \(\|g(t)-B(t)\mu\|^2/4\). [Linear-Gaussian conditioning background](https://users.aalto.fi/~ssarkka/course_ox2013/pdf/handout5.pdf)

The zero reference predicts the population mean at all leads. Persistence carries the last available noisy position separately for each mass. If a mass is never observed in a given trajectory, persistence uses its zero prior mean.

To reproduce the oracle, deterministic references and validation checks, run the following command at the public repository root. Supply `--output` to write the artifacts to another directory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python experiments/extrapolation/spring_chain/oracle.py
```

The executable checks the mechanical eigenvalue equation, unit marginal variance, chronological splits, masking, and an independent observation-space conditioning formula on three test schedules. `results/oracle.json` contains split and source hashes, scores in all three horizon bands, and 128 per-lead scores for each reference. `results/oracle_test.npz` stores the posterior means and variances for every held-out mass and query. [Oracle source](oracle.py) · [Computed scores](results/oracle.json)
