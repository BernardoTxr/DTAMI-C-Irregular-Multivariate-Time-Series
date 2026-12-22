# Fixed ASOC comparator panel

The comparator identities are frozen before any new preflight or final test
result is inspected. The panel spans deterministic persistence, missingness-aware
recurrence, irregular-time attention, multiscale attention, transformable patch
graphs, hypergraphs, numerical continuous-time dynamics, and DTAMI-C's analytic
complex-spectral transition.

Preflights are feasibility checks only. They may establish that a fixed model can
load data, train with finite validation loss, and reload its checkpoint strictly;
they must not rank models or replace a model because another obtains a better
validation or test score. A failed fixed comparator is retained in the audit trail
and requires an explicit protocol decision before any campaign can proceed.

The frozen nine-model panel is LastObservation, GRU_D, mTAN, Warpformer,
tPatchGNN, HyperIMTS, Latent_ODE, APN, and DTAMI_C. tPatchGNN (ICML 2024),
HyperIMTS (ICML 2025), and APN (AAAI 2026 Oral) are included as recent,
recognizable irregular-forecasting methods evaluated on the same P12, Human
Activity, and USHCN benchmark family. APN adds a modern adaptive-patching
accuracy/efficiency comparator without expanding the repository into another
large dependency family.

The retained APN implementation is trained through PyOmniTS's common
`Exp_Main` path: one Adam optimizer updates all trainable parameters, including
the adaptive patch parameters. Dataset-specific architecture, batch, dropout,
and learning-rate settings follow the retained PyOmniTS APN scripts. This is a
predeclared runner-level comparability choice, not a claim of exact parity with
every component of APN's separate standalone training stack.
