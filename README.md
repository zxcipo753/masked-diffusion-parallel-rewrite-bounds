# Information Bounds for Parallel Permutation Sampling with Bounded Rewrites

**Peiwei Wu and Qian Peng**  
December 26, 2026 · [Manuscript](main.pdf) · [LaTeX source](main.tex) · [Finite checks](verify.py)

With one rewrite per round and about `sqrt(n)` rounds, exact uniform permutation sampling requires one quarter of `log2(n!)` in seed–output mutual information to leading order. A static seed needs one half of `log2(n!)` in entropy. The same predictable product sampler model underlies both optimizations.

## Reading guide

| Question | Location |
| --- | --- |
| What can a sampler generate from independent row draws? | Sections 2–3, (A)–(C) |
| How can information in discarded writes reach the final word? | Sections 4–6, (D) |
| When do seed entropy and the log number of plans differ from information? | Section 7, (E)–(H) |
| Which finite support bounds are sharp? | Section 8, (I) and Theorems 8–9 |
| What did the five-slot model test detect? | Section 9, Table 2 |

A batch fixes its destinations and row laws before sampling. Each occupied destination written again counts against that round's cap, even if its value stays unchanged. The converse permits full access to earlier proposals. It applies to disjoint all-different blocks with a common rewrite budget. The matching rates are proved for one permutation. The fixed-success result leaves invalid outputs unconstrained.

## Reproduce the finite checks

Run the following from the directory containing the source files with Python 3.8 or newer. Only the standard library is used.

```sh
python3 -I -B -W error verify.py
```

The program checks all four-slot first-round support multisets up to row permutation, the 24 completions and the mixture weights. On ten slots it checks the column classifications and numerical bounds used in the proof, then constructs every word in the three attaining plans. The counts are 36, 360 and 3,600 at rewrite budgets zero, one and two. The ten-slot upper bound uses the analytic reduction in Section 8.1. The script also checks both witness paths and enumerates all nine uniform-menu laws, encloses scalar optima, tests loss and queue inequalities on finite examples, and checks two seed constructions.

The final check recomputes the five-slot summary from the numerical sufficient statistics in the script. Each row supplies serial validity and unconditional valid collision mass, followed by three pairs of integer counts for the serial, product and four-component laws. These give the valid singles and the equal valid pairs out of 10,000 trials each. The calculations of the binomial limits use floating point. The rate theorems are proved analytically.

## Experimental scope

The LLaDA-8B-Instruct diagnostic used 38,832 cached masked inputs and 4,320,000 sampled five-tuples. Neither of the two sets of 24 fixed prompts produced a primary detection above four, including when the full probability tables were used. A stronger permutation-only statistic crossed four on one full table and on no sampled prompt. The primary statistic is a lower bound. Failure to cross four leaves open whether a four-component representation exists. The diagnostic used serial filling and one-pass controls with no rewrites. It does not measure optimal rewrite cost.

The included summaries allow the reported arithmetic to be checked without model inference. Checkpoint weights, prompts, individual draws and kernel tables are outside this package.

## Build and integrity

Compile twice with a current LaTeX installation. The bibliography is inline. The PDF uses Latin Modern and the standard AMS, geometry, booktabs, microtype, xcolor and hyperref packages.

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Verify the distributed files before recompiling. Rebuilding can change PDF metadata and the file digest.

```sh
shasum -a 256 -c SHA256SUMS.txt
```

The manifest covers the seven source, document and metadata files. It excludes itself and its enclosing archive.

## Citation and terms

Cite Peiwei Wu and Qian Peng, *Information Bounds for Parallel Permutation Sampling with Bounded Rewrites* (2026). See [CITATION.cff](CITATION.cff) for structured metadata. Correspondence goes to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).

The [license](LICENSE) covers the manuscript and documentation under CC BY 4.0 and the Python verifier under MIT.
