# LipidDeconv

Forward model and inference for 13C mass isotopologue distributions (MIDs) of intact
lipids measured by LC/MS. Given a lipid's structure (tail lengths, head group),
LipidDeconv predicts its labeling pattern from an acetyl-CoA MID, a head-group MID, and
each tail's old/new fraction, and can fit those back out of real data.

## The idea

A lipid's tails are built by concatenating 2-carbon acetyl-CoA units; combining
independently-labeled carbon pools is a convolution of their MIDs. Each tail is a simple
two-component mixture: with probability `f_old` it's intact, never-resynthesized stock
(unlabeled, predating the tracer), and with probability `1 - f_old` it's assembled
entirely fresh from the sample's shared acetyl-CoA pool:

```
tail (k carbons)  =  f_old * unlabeled  +  (1 - f_old) * (acetyl_coa ⊛ ... ⊛ acetyl_coa)   (k/2 units)
lipid              =  tail_1 ⊛ tail_2 ⊛ ... ⊛ head_group
```

`f_old` is fit independently per (lipid, tail) -- different fatty acid species can have
very different turnover rates -- but the "new" fraction of every tail in a sample draws
from the same shared acetyl-CoA pool, exactly like acetyl-CoA is a common pool in real
cell biochemistry. Head-group labeling can come from many metabolic origins, so it's
treated as a free, fitted MID of its own rather than derived from a mechanism, with no
old/new split of its own.

See [`src/lipiddeconv/model.py`](src/lipiddeconv/model.py) for the full docstring
walkthrough of the math.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"
```

## Quick start

```python
import numpy as np
from lipiddeconv import LipidSpec, lipid_mid, parse_lipid_name

spec = parse_lipid_name("PC(16:0/18:1)")
acetyl_coa = np.array([0.7, 0.05, 0.25])         # [M+0, M+1, M+2]
head = np.array([1.0] + [0.0] * spec.head_carbons)  # unlabeled head group

predicted_mid = lipid_mid(spec, acetyl_coa, head)
```

To fit real data, load it into a `Dataset` and call `fit`:

```python
import pandas as pd
from lipiddeconv import FitConfig, LipidSpec, fit, load_long_format

specs = {
    "PC(16:0/18:1)": LipidSpec("PC(16:0/18:1)", tails=[16, 18], head_carbons=8, head_class="PC"),
    # ... one LipidSpec per lipid in your data; parse_lipid_name() covers the common case
}
raw = pd.read_excel("your_labeling_data.xlsx")
dataset = load_long_format(raw, specs)

result = fit(dataset, FitConfig())
result.acetyl_coa_table()    # inferred acetyl-CoA MID per sample
result.head_group_table()    # inferred head-group MID per class
result.serine_table()        # inferred serine-pool MID per sample (only if any lipid has a backbone tail)
result.composition_table()   # "how was each tail made" -- per-lipid, per-tail old/new fraction
```

Walk through a full worked example, including simulating data, fitting it, checking the
fit, and reading off bootstrap confidence intervals, in
[`notebooks/demo.ipynb`](notebooks/demo.ipynb).

## Package layout

| module | purpose |
|---|---|
| `mid.py` | MID convolution primitives (`convolve`, `conv_power`, `delta`, `normalize`) |
| `spec.py` | `LipidSpec` (tail/head/backbone structure) and `parse_lipid_name` |
| `model.py` | The forward model: `lipid_mid`, per-tail old/new mixture (`f_old`) |
| `params.py` | Unconstrained <-> simplex parameter packing for the optimizer |
| `infer.py` | `fit`, `bootstrap_fit`, `FitConfig`, `FitResult` |
| `io.py` | `Dataset`, loaders for this group's long-format and El-MAVEN exports |
| `plot.py` | Fit diagnostics (measured vs. predicted, inferred pools, composition) |

## Important caveats

- **Input data is assumed already corrected for natural isotope abundance** (as
  El-MAVEN/AccuCor output typically is). LipidDeconv does not do NA correction itself.
- **A tail's `f_old` doesn't track *how* the "new" fraction was made.** There's no
  separate elongation-pool, pre-existing-base-chain, or route-mixture modeling -- a
  tail's whole structural length is either old, or entirely fresh from the one shared
  acetyl-CoA pool, regardless of whether real biosynthesis used FAS alone or additionally
  involved an ELOVL elongase step. If you need that mechanistic distinction, it isn't
  currently supported.
- **`f_old` is fit independently per (lipid, tail), with no coupling to the head group.**
  That's a deliberate simplification (there's no single whole-lipid "this entire molecule
  predates the tracer" parameter tying a tail's oldness to its own lipid's head), but it
  means a single tail's own MID is sometimes not enough information to pin `f_old` down
  tightly on its own -- especially under `loss_kind="kl"` (see `tests/test_infer.py`'s
  `test_synthetic_recovery` for a concrete, measured example: individual per-tail `f_old`
  recovery is noticeably less reliable than the shared acetyl-CoA/head-group pools under
  KL loss). Look at `bootstrap_fit()` confidence intervals for `f_old` specifically before
  trusting a single point estimate, more so than for the shared pools.
- **Sphingolipids (Cer, SM, HexCer) need a hand-built `LipidSpec`.** A sphingoid-base
  tail isn't a plain acetyl-CoA-derived tail -- serine palmitoyltransferase makes it via
  a decarboxylative condensation of serine with a fatty acyl-CoA: all 3 carbons of serine
  (e.g. for an 18-carbon d18:1 backbone) are drawn intact from a separate, fitted
  **serine pool** -- shared across every lipid in a sample, just like the acetyl-CoA pool
  -- rather than the acetyl-CoA pool; the rest of the tail (15, an odd count) still goes
  through the ordinary acetyl-CoA route, and it's exactly that oddness that reflects the
  condensation's 1-carbon CO2 loss (not a separate parameter). Mark that tail with
  `LipidSpec(..., backbone={tail_index: n_serine})` (`n_serine=3` for a standard serine
  condensation); `head_carbons` is untouched. `fit()` automatically fits a serine-pool
  MID per sample whenever the dataset has any backbone tail, reported via
  `result.serine_table()`. See `demo.ipynb` section 8 for the mechanism.
  `parse_lipid_name` still rejects sphingolipid name strings, since it has no way to
  infer the serine-carbon count from a name alone.
- **Odd-chain tails otherwise (non-backbone) are out of scope for v1** -- every ordinary
  tail must have an even carbon count.
- **A head-group MID with many free channels can absorb misfit.** Always look at
  `result.correlation_matrix()` and, ideally, `bootstrap_fit()` confidence intervals
  alongside point estimates -- don't trust a single fit blindly, especially for a head
  class with few lipids sharing it.

## Tests

```bash
pytest                       # fast unit tests
pytest -m slow                # + the synthetic-recovery gate (~5-10 min)
```

`tests/test_infer.py::test_synthetic_recovery` simulates lipids from known ground-truth
acetyl-CoA/head-group MIDs, fits them, and checks the fit recovers the truth. Treat a
failure there as a red flag before trusting `fit()` on real data.
