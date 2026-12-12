# Steel search decisions

## Expectation before the 30-seed comparison

After the seed-0 pilot, we expect constrained EI to reduce elongation violations while remaining competitive in the fraction of runs reaching the top 5% of feasible steels. Report the observed paired outcomes without assuming a winner. If any run stops early, report the query count and the violation rate after initialization alongside failure counts.

## Candidate pool

The audit in `results/pool_audit.txt` found 312 rows, 9 missing elongation measurements and no exact duplicate composition vectors. Exclude the 9 rows because their constraint status is unknown. Retain all 303 complete rows, including those below the threshold.

## Constraint and evaluation

The proportions below 3%, 5% and 8% elongation are 4/303, 14/303 and 36/303. Choose 8% before comparing methods to make failures frequent enough to study. This is a benchmark threshold. A measured value of exactly 8% qualifies.

Only the evaluator may use all 267 qualifying rows to calculate the top 5% yield-strength cutoff. Use the 14th highest qualifying yield strength and include ties at the cutoff. Keep the cutoff hidden during selection.

## Budget and comparison

The budget is floor(303 × 0.10) = 30 queries per method per seed. Draw five distinct candidates uniformly without replacement and share them in order across all three methods. Count initial violations and report them separately from violations during the next 25 queries. Apply the lower-bound filter only after initialization. Stop constrained EI if no remaining candidate clears it. Keep stopped runs in the success-rate denominator.

## Selection model

Fit a StandardScaler to the observed compositions only. Use a fixed Matérn 5/2 kernel with length scale 3.6 (about the square root of 13 standardized inputs) and a WhiteKernel variance of 0.01 in normalized target units. Fixed settings reduce fitting instability with five observations. Update the posterior each round. Both EI rules use the largest observed yield strength as the improvement reference, including failed tests, to isolate the effect of filtering. Only qualifying measurements count toward reported best feasible strength.

After initialization, constrained EI screens for predicted elongation mean minus one predictive standard deviation of at least 8%. This is a heuristic screening margin, not a safety guarantee. Stop if the screen is empty. These settings were fixed after the seed-0 pilot and before the 30-seed comparison, and were not changed after seeing its results.

## AI assistance

The student chose the topic, posed the research question (whether an elongation constraint reduces failed experiments while keeping yield strength high) and chose the hypothesis from options the AI tools laid out; the AI tools helped word them.
OpenAI Codex helped draft the audit script, interpret the aggregate counts and document the design. The student ran the audit in the advmi environment.
Codex also implemented the query selection pilot and proposed the fixed kernel and screening parameters.
Claude (Anthropic) reviewed the campaign and evaluation code against the course rules, drafted the README, wrote the post-hoc analysis scripts (scripts/03_diagnose.py, scripts/04_method_figures.py), and drafted the slide deck and the English talk script. The student ran every script in the advmi environment and checked the reproduction in a fresh clone and environment.
