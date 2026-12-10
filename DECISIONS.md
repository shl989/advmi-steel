# Steel search decisions

## Candidate pool

The audit in `results/pool_audit.txt` found 312 rows, 9 missing elongation measurements and no exact duplicate composition vectors. Exclude the 9 rows because their constraint status is unknown. Retain all 303 complete rows, including those below the threshold.

## Constraint and evaluation

The proportions below 3%, 5% and 8% elongation are 4/303, 14/303 and 36/303. Choose 8% before comparing methods to make failures frequent enough to study. This is a benchmark threshold. A measured value of exactly 8% qualifies.

Only the evaluator may use all 267 qualifying rows to calculate the top 5% yield-strength cutoff. Use the 14th highest qualifying yield strength and include ties at the cutoff. Keep the cutoff hidden during selection.

## Budget and comparison

The budget is floor(303 × 0.10) = 30 queries per method per seed. Draw five distinct candidates uniformly without replacement and share them in order across all three methods. Count initial violations and report them separately from violations during the next 25 queries. Apply the lower-bound filter only after initialization. Stop constrained EI if no remaining candidate clears it. Keep stopped runs in the success-rate denominator.

## AI assistance

OpenAI Codex helped draft the audit script, interpret the aggregate counts and document the design. The student ran the audit in the advmi environment.
