# FIGURES: bilingual rule and figure list

The piece is written in Turkish; other editions come later. Prose and tables are cheap to translate;
figures are not. So every figure exists in every language of `[language].figures` from the first render.

## Rules

1. One generator per figure in `scripts/fig/`, called with `--lang <code>`. Output folders `figures/<lang>/`.
2. **All text comes from one string table** (`scripts/fig/i18n.py`, based on `kits/bilingual/`): one tuple of translations
   per key. No string literal in plotting code: titles, subtitles, axis labels, legend entries, annotations, in-figure
   captions, units.
3. Each figure writes PNG + SVG + CSV (the plotted data). Decimal separator is the same in all languages (dot) unless the
   brief says otherwise.
4. Layout is tested with the **longest** language. A test renders every figure in every language and fails on text
   clipped outside the canvas (`kits/bilingual/clipcheck.py`).
5. Style from `configs/palette.yaml`. Meaning is never carried by colour alone (marker shapes differ by arm). Fixed styling
   per arm across all figures.
6. No author or illustrator credits inside images. A noise band is drawn wherever a difference is shown and labelled as
   evaluation noise.
7. Figures read only `results/master.csv` and documented extras (training logs, parity JSON, a named data file).
8. Tables are exported as CSV and Markdown from the same data (`reports/tables/`), with column headers in every language.

## List (from the plan; edit when the plan changes)

| ID | Content | Needs results? | Phase |
|---|---|---|---|
| F1 | Opening figure: stacked bar of bytes by component (embeddings, attention, FFN, norms), parent versus converted | yes (Q1) | P9 |
| F2 | Weights before and after absmean rounding (histogram to three levels) | no (parent tensors) | P2 |
| F3 | Data flow of a ternary linear layer (8-bit activation, ternary weight, scale) | no | P2 |
| F4 | The three conversion steps and where each loss enters | no | P3 |
| F6 | MNLI-m and MNLI-mm accuracy by arm with intervals and the noise band | yes (Q2) | P9 |
| F7 | Perplexity (log scale) and general-task scores by arm, chance lines | yes (Q3) | P9 |
| F8 | PTQ versus trained conversion on perplexity and MNLI | yes (Q4) | P9 |
| F9 | Memory, time to first token, decode tokens per second and energy versus batch and context, kernel path labelled | yes (Q6) | P9 |
| F10 | Quality (MNLI, perplexity) against whole-model bytes, all arms | yes (Q1 to Q4, Q6) | P9 |
| T1 | Arms and what each controls for | no | P9 |
| T2 | Differences from the paper (tokens, hardware, corpus, hyperparameter sources, metric set, sequence length) | no | P9 |
| T3 | Footprint table, including the paper's memory basis versus ours | yes (Q1) | P9 |
| T4 | Full results table, every arm and metric with intervals (appendix and repo) | yes | P9 |
| T5 | Efficiency table: metric, kernel path, value, spread over repeats | yes (Q6) | P9 |

(F5 was merged into F1 in the plan; the id is not reused.)
