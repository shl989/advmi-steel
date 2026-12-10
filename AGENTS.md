# Steel strength project

- Run Python in the WSL Ubuntu `advmi` environment. Use matminer's `steel_strength` dataset and stop if loading fails.
- Report missing data and duplicate compositions before filtering. Keep the threshold and candidate pool provisional until the audit is reviewed.
- Use only element weight percentages as inputs. Fit preprocessing on queried rows inside each run.
- Reveal yield strength and elongation only after selecting a candidate. Keep aggregate audit statistics separate from selection. Test the query order and log composition, result, UTC time and source.
- Compare uniform random, unconstrained EI and lower-bound constrained EI on the same pool with identical five random starts for each of 30 paired seeds. Count the starts toward failures and the budget of floor(10% of the final pool), capped at 150.
- Record decisions and AI assistance. Ask before deleting files.
