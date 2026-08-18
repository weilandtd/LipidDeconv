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
cell biochemistry. Head-group labeling can come from many metabolic origins and differs
lipid to lipid, so it's fit as its own free MID **per lipid** (not shared across lipids
of the same class), with no old/new split of its own.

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
    "PC(16:0/18:1)": LipidSpec(
        "PC(16:0/18:1)", tails=[16, 18], head_carbons=5, head_class="PC", glycerol_carbons=3
    ),
    # ... one LipidSpec per lipid in your data; parse_lipid_name() covers the common case
}
raw = pd.read_excel("your_labeling_data.xlsx")
dataset = load_long_format(raw, specs)

result = fit(dataset, FitConfig())
result.acetyl_coa_table()    # inferred acetyl-CoA MID per sample
result.head_group_table()    # inferred head-group MID per lipid
result.serine_table()        # inferred serine-pool MID per sample (only if any lipid has a backbone tail)
result.glycerol_table()      # inferred glycerol-pool MID per sample (only if any lipid has a glycerol backbone)
result.unsat_f_old_table()   # inferred (f_old_0, f_old_1) desaturation-flavor pool per sample (flavor-split tails only)
result.composition_table()   # "how was each tail made" -- per-sample, per-lipid, per-tail old/new fraction and pool
```

Walk through a full worked example, including simulating data, fitting it, checking the
fit, and reading off bootstrap confidence intervals, in
[`notebooks/demo.ipynb`](notebooks/demo.ipynb). For a real-data run covering many
species and every pool mechanism at once, see
[`notebooks/panpedcan_lipid_inference.ipynb`](notebooks/panpedcan_lipid_inference.ipynb).

## Package layout

| module | purpose |
|---|---|
| `mid.py` | MID convolution primitives (`convolve`, `conv_power`, `delta`, `normalize`) |
| `spec.py` | `LipidSpec` (tail/head/backbone/glycerol/desaturation-flavor structure) and `parse_lipid_name` |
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
- **`f_old` is fit independently per (lipid, tail), with no coupling to the head group,
  and the head-group MID is fit independently per lipid too, with no coupling to other
  lipids of the same class.** Both are deliberate simplifications (there's no single
  whole-lipid "this entire molecule predates the tracer" parameter tying a tail's oldness
  to its own lipid's head, and no assumption that same-class lipids' polar heads are
  labeled identically), but it means a single lipid's own MID is often the *only*
  information pinning down both its tails' `f_old` and its own head simplex -- especially
  under `loss_kind="kl"` (see `tests/test_infer.py`'s `test_synthetic_recovery` for a
  concrete, measured example: individual per-tail `f_old` and per-lipid head recovery are
  both noticeably less reliable than the acetyl-CoA/serine/glycerol/desaturation-flavor
  pools that *are* shared across many lipids, which is what keeps them identifiable at
  all). Look at `bootstrap_fit()` confidence intervals for `f_old` and `head` specifically
  before trusting a single point estimate, more so than for the shared pools.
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
- **Glycerolipids' glycerol backbone is a separate, fitted `glycerol` pool, not part of
  `head_carbons`.** Unlike serine, glycerol's 3 carbons aren't fused into either tail's
  own chain -- they're a standalone unit esterified independently to each tail and to the
  head group -- so they're convolved in alongside the head-group MID rather than appended
  onto a tail (`LipidSpec.glycerol_carbons`, `model.lipid_mid`'s `glycerol=` argument).
  It's nonetheless a *per-sample* shared pool, just like the acetyl-CoA and serine pools
  (not per head-class like `head`) -- glycerol-3-phosphate is one common metabolic pool
  regardless of which polar head a given lipid carries. `parse_lipid_name` sets this
  automatically (`glycerol_carbons=3`) for every class it supports; `head_carbons` now
  means only the carbons *after* the glycerol backbone (e.g. choline alone for PC, not
  choline + glycerol). `fit()` automatically fits a glycerol-pool MID per sample whenever
  the dataset has any glycerolipid, reported via `result.glycerol_table()`. See
  `demo.ipynb` section 9. Two known, unaffected limitations of the same shape as the
  sphingolipid one above: phosphatidylserine's own head-side serine, and
  phosphatidylglycerol's head-side *second* glycerol, both still stay lumped into
  `head_carbons` for now -- only the backbone glycerol (esterified to both tails) is
  routed through this mechanism.
- **A long-chain tail (>= 16 carbons) can split its `f_old` across three desaturation
  flavors instead of being its own free parameter.** `LipidSpec.unsat_weights = {tail_index:
  (w0, w1, w2)}` gives a *known, fixed* population split across `:0` (saturated), `:1`
  (monounsaturated), and `:2` (2+ double bonds, i.e. polyunsaturated). `:0` and `:1` each
  draw their old-fraction from a separate, fitted, **per-sample shared** pool (`f_old_0`,
  `f_old_1` -- shared across every flavor-split tail in a sample, just like the
  acetyl-CoA/serine/glycerol pools); `:2` is fixed at `spec.UNSAT_FLAVOR2_F_OLD = 1.0`
  (always old, never fit) -- in this model a polyunsaturated tail is never freshly
  synthesized, since FADS1/2 act on essential, diet-derived precursors rather than a
  purely acetyl-CoA-derived route. Because every flavor shares the same old/new pieces,
  a flavor-split tail's predicted MID collapses to one effective `f_old = w0*f_old_0 +
  w1*f_old_1 + w2*1.0` (`model.unsat_effective_f_old`) -- **the weights must stay a fixed
  input, not a free parameter**, or `f_old_0`/`f_old_1` become unidentifiable (any target
  value is reachable by infinitely many weight/pool-value combinations). Fixed, known
  weights break that degeneracy: several tails with *different* weight compositions,
  sharing the same two pool values, jointly constrain them -- verified in
  `tests/test_infer.py::test_fit_recovers_shared_unsat_pool_from_differently_weighted_tails`.
  `fit()` automatically fits the shared pool per sample whenever the dataset has any
  flavor-split tail, reported via `result.unsat_f_old_table()`. Tails below 16 carbons, or
  simply omitted from `unsat_weights`, keep the ordinary single free per-tail `f_old`.
- **`composition_table()` is per-(sample, lipid, tail), with a `pool` column.** A
  flavor-split tail's `old_fraction` is now its *effective* old-fraction (derived from
  `unsat_effective_f_old`, since the forward model never reads that tail's own `f_old`
  free-parameter slot -- reporting it directly would be meaningless), which genuinely
  varies by sample, so the table carries a `sample_id` column natively rather than
  needing one added by the caller. `pool` names where `old_fraction` came from --
  `"f_old"` for an ordinary tail, `"unsat:0"`/`"unsat:1"`/`"unsat:2"` for a flavor-split
  one. `plot.plot_composition` colors each tail's "new" bar segment by `pool`;
  `plot.plot_composition_by_pool` splits them into one subplot per pool for a clearer
  view when a fit mixes several pools. Both take an optional `sample_id=` (required only
  if `result` spans more than one sample).
- **Odd-chain tails otherwise (non-backbone) are out of scope for v1** -- every ordinary
  tail must have an even carbon count.
- **A head-group MID with many free channels can absorb misfit.** Always look at
  `result.correlation_matrix()` and, ideally, `bootstrap_fit()` confidence intervals
  alongside point estimates -- don't trust a single fit blindly, especially for a lipid
  with few observed mass channels of its own (there's no other same-class lipid's data to
  fall back on, since the head pool isn't shared -- see the `f_old`/head-group bullet
  above).

## Tests

```bash
pytest                       # fast unit tests
pytest -m slow                # + the synthetic-recovery gate (~5-10 min)
```

`tests/test_infer.py::test_synthetic_recovery` simulates lipids from known ground-truth
acetyl-CoA/head-group MIDs, fits them, and checks the fit recovers the truth. Treat a
failure there as a red flag before trusting `fit()` on real data.
