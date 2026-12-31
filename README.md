# Neural PDE solvers

Four neural methods for partial differential equations, each written in PyTorch without a PDE
library. My solutions for the final project of Deep Learning for PDEs in Engineering Physics at
TU Munich.

![Reference, prediction and error for the four problems](assets/results.gif)

## Results

Relative L2 error on the course test sets.

| Problem | Method | Error |
|---|---|---|
| A. Recover Young's modulus from displacement | Inverse PINN with a trigonometric prior | u 1.94 %, k 8.5 % |
| B. Darcy flow in a heterogeneous medium | Deep Ritz with hard boundary conditions | 2.96 % |
| C. Heat conduction surrogate | Fourier neural operator | 2.97 % |
| D. Burgers traffic flow | DeepONet, supervised | 6.75 % |

## Code logic

### A. Inverse PINN (`project_A/project_A_inverse_pinn.ipynb`)

Unknowns: displacement `u(x)` and stiffness `k(x)` in `-(k u')' = 9.81`, with `u = 0` at both
ends.

- Two networks, one for `u` and one for `k`, four hidden layers of 60 with a sine activation.
  A softplus output keeps `k` positive.
- Loss: data on the observed `u`, the equation residual from automatic differentiation
  (weight 20), the boundary values (weight 10) and a prior (weight 100).
- The prior pulls `k` towards `B + w1 sin²(2πx) + w2 sin²(πx)`, with `B`, `w1` and `w2`
  learned. It builds in the expectation of two peaks, so the result for `k` depends on it.
  The report shows the failure without it.
- Adam for 600 epochs on 20,000 collocation points, then L-BFGS.

### B. Deep Ritz (`project_B/project_B_deep_ritz.ipynb`)

- Minimises the energy `∫ ½ μ |∇u|²` with 200 × 200 Gauss-Legendre quadrature points.
- The boundary condition is built into the output,
  `u = (1 - x) + x(1 - x) y(1 - y) N(x, y)`, so no boundary loss is needed.
- `N` has eight tanh layers of 128. Adam for 10,000 epochs, then L-BFGS.

### C. Fourier neural operator (`project_C/project_C_fno.ipynb`)

- Maps the input field to the solution field.
- Four layers, each a spectral convolution (FFT, keep 12 modes per direction, multiply by
  complex weights, inverse FFT) added to a 1 × 1 convolution, then GELU. Width 32.
- Mean squared error, Adam, 300 epochs.

### D. DeepONet (`project_D/project_D_deeponet.ipynb`)

- The branch net reads the initial condition at 256 points; the trunk net reads `(t, x)`.
  The prediction is their dot product (128 terms) plus a bias.
- Each step trains on 2,000 random space-time points. The loss is the L2 norm of the error.
- Adam for 2,000 epochs, halving the step size every 500.

## Running

Download the data from
[dno4pdes on Kaggle](https://www.kaggle.com/datasets/yhzang32/dno4pdes) into `data/`, then

```bash
pip install -r requirements.txt
```

and run each notebook from its own folder.

## Report

Method, training details and discussion: [report/Report.pdf](report/Report.pdf).
