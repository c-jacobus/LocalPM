"""PROMOTED into `hyppm/paint_scatter.py` (per explicit user instruction: "continue with the chunked
gates and promote once clean"). This file now re-exports it instead of keeping a second,
driftable copy -- every existing `import paint_scatter_multi` keeps working unchanged.

Promotion evidence, both suites green against the promoted files themselves:
  * `tests/test_p_paint_layer.py`  -- 10/10, `results/gate_P_paint_layer.json`
    (numerics: DISCO-DJ agreement incl. both VJPs, mass conservation, kernel limits, the
    no-discrete-imaging property that catches the Gauss-Hermite triple-imaging bug, SVD rank
    behaviour, gradient fidelity, psi_1 exactness, prolongation, schedule, stochastic log-det)
  * `tests/test_q_paint_chunked.py` -- 6/6, `results/gate_Q_paint_chunked.json`
    (chunk invariance of forward, both VJPs and the end-to-end deposit; the TSC-only order
    restriction enforced at the API boundary; the memory ceiling as a measured number; and a
    direct check that importing this layer does not perturb `hyppm.hyperbolic`/`operators`)
  * the force-solve gates unaffected: E4, E5, D and all momentum sub-tests re-run and pass.
"""
from hyppm.paint_scatter import *  # noqa: F401,F403
from hyppm import paint_scatter as _promoted
globals().update({k: v for k, v in vars(_promoted).items()
                  if not k.startswith('__')})
