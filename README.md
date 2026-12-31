# Companion code: the low-intensity time constant of four-dimensional random interlacements

Code companion to the **already published** paper-only repository:

* Paper: *The low-intensity time constant of four-dimensional random interlacements* (Yitzchak Shmalo)
* Paper repository: <https://github.com/yspennstate/four-dimensional-random-interlacements>
* Zenodo DOI: [10.5281/zenodo.25394496](https://doi.org/10.5281/zenodo.25394496)

This repository only adds code. The paper (LaTeX and PDF) lives in the repository above and is not modified or duplicated here.

## What the paper does

The paper determines the exact low-intensity asymptotics of the chemical-distance time constant for random interlacements on Z^4, and the local scaling limit of chemical balls (a branching Brownian tree). The proof combines a macroscopic upper bound by branching explorations on sparse planar grids, a matching lower bound by run encodings with an exponential displacement tilt, and a two-ball decoupling inequality.

## Important: what these scripts are and are not

All checks are finite (bounded boxes, bounded N, finite sample sizes) or Monte Carlo with fixed seeds, or low-dimensional numerical quadrature. They test deterministic lemmas, exact finite identities and recursions used in the proof; they do not prove statements about all N, all intensities u, or the almost-sure and infinite-volume parts of the paper. Quadrature and Monte Carlo values are numerical evidence, not proofs.

**Finite numerical or exact checks here, formal proofs in the paper.** Nothing in this repository is a formal proof, and nothing is machine-checked in Lean or Coq. A script that prints PASS means only that the finite instances it tests behave as the paper says. Where a script quotes a lemma number or a manuscript line number, the reference is to the manuscript version the check was written against; numbering in the published PDF may differ slightly.

## Scripts

All scripts are self-contained, take no arguments, read no input files, use no network, and exit with status 0 when every check passes.

| Script | What it checks |
|---|---|
| `scripts/suite_a1_finite_identities.py` | Finite inequalities and identities: the deterministic metric lemma (870,384 tuples), exact walk reversal and last-exit identities, 3-thick frame routing on grids, Lah numbers for run grouping, loop erasure charging, the base-rate MGF and tilt, the rejection kernel, and the rotation lemma. |
| `scripts/suite_a2_extra_lemmas.py` | Greedy disjoint test selection with random run order (defects lemma), the exact inclusion-exclusion identity of the fresh-path lemma on a finite Markov-chain surrogate, and the discrete two-ball rejection coupling distribution. |
| `scripts/suite_a3_adversarial.py` | Adversarial suite: scaling limits, a 4D Green's function quadrature, branching Brownian motion moments, the metric lemma, exact reversal identities, exhaustive frame routing, branching-lemma parameter feasibility, predecessor encoding, loop erasure on random graphs, the MGF, a 200k-draw coupling check, the lower-bound induction and the rotation density. |
| `scripts/suite_b1_exact_markov_and_bbm.py` | Eleven checks: metric lemma (including the floor correction needed when m does not divide N), Fourier and last-exit identities, overlap identity, sparse-grid routing, BBM and survival, ordered groups and Lah numbers, loop erasure, MGF and base rate, two-ball coupling, multiscale renormalization, rotation lemma. Uses exact Fractions where possible. |
| `scripts/suite_b2_routing_and_renormalization.py` | Eleven suites on deterministic routing with one bad site (straight at most N+5 steps, turn at most 2N), 2-wide outer ring bypass, potential-theoretic identities, combinatorial run-grouping bounds and renormalization inductions. |

Requirements: Python 3.9 or newer, standard library only.

## Run

```bash
cd scripts
python3 scripts/suite_a1_finite_identities.py
python3 scripts/suite_a2_extra_lemmas.py
python3 scripts/suite_a3_adversarial.py
python3 scripts/suite_b1_exact_markov_and_bbm.py
python3 scripts/suite_b2_routing_and_renormalization.py
```

Each script runs in well under 30 seconds on a laptop. Some use a fixed random seed, so output is reproducible on the same Python version; Monte Carlo digits and timing lines can differ across Python versions or platforms.

## Recorded offline run

Run on 31 Dec 2026, macOS, no network access, 30 s limit per script. Full stdout is saved in [`outputs/`](outputs/).

| Script | Result | Wall time | Python | Output |
|---|---|---|---|---|
| `suite_a1_finite_identities.py` | PASS | 14.1 s | 3.9.6 | `outputs/suite_a1_finite_identities.out.log` |
| `suite_a2_extra_lemmas.py` | PASS | 0.6 s | 3.9.6 | `outputs/suite_a2_extra_lemmas.out.log` |
| `suite_a3_adversarial.py` | PASS | 2.6 s | 3.9.6 | `outputs/suite_a3_adversarial.out.log` |
| `suite_b1_exact_markov_and_bbm.py` | PASS | 0.6 s | 3.9.6 | `outputs/suite_b1_exact_markov_and_bbm.out.log` |
| `suite_b2_routing_and_renormalization.py` | PASS | 8.4 s | 3.9.6 | `outputs/suite_b2_routing_and_renormalization.out.log` |

## AI provenance

The mathematics, the paper and these check scripts were produced by AI agents (Claude by Anthropic and Codex by OpenAI) working with Math Brain and inside the Brain Framework; the paper's acknowledgments say the same. This release bundle was curated, privacy-screened and test-run by an AI assistant, which removed all internal agent infrastructure. The scripts were not independently reviewed line by line by a human. Please treat them as computational evidence and reproducible sanity checks, and re-derive anything you rely on.

* Math Brain (public snapshot, code and tests): <https://github.com/yspennstate/math-brain-public>
* Math Brain paper, "Math Brain: shared, auditable memory for multi-agent mathematical research" (Oct 2026): <https://github.com/yspennstate/math-brain-public/tree/main/papers/math-brain-2026-10-24>
* Brain Framework: <https://github.com/yspennstate/brain-framework-public>

## License

MIT, see [LICENSE](LICENSE).
