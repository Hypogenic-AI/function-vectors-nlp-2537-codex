# Function Vectors for Summarization

This project tests whether function-vector ideas can generalize from simple tasks to summarization, and whether those vectors can help decode default summarization constraints in aligned LLMs.

The implementation uses real OpenAI API calls (`gpt-4.1-mini`/`gpt-4.1` + `text-embedding-3-large`) on local CNN/DailyMail, XSum, and SAMSum datasets.

## Key Findings
- Vector-steered control did not outperform prompt-only control on compliance in this pilot: `0.802` vs `0.844`.
- Vector-steered outputs had slightly better mean ROUGE-L than prompt-only: `0.174` vs `0.163`.
- No paired test survived FDR correction (`0/24` significant at q < 0.05).
- Default no-control behavior differed strongly by dataset (mean summary words): CNN `131.75`, XSum `118.13`, SAMSum `44.13`.

## Reproduce
1. Activate environment:
```bash
source .venv/bin/activate
```

2. Run experiments (API calls):
```bash
python src/run_experiments.py
```

3. Run analysis and plots:
```bash
python src/analyze_results.py
```

## File Structure
- `planning.md`: phase-0/1 motivation and experiment plan.
- `src/run_experiments.py`: API-backed experiment runner.
- `src/analyze_results.py`: statistical analysis and plotting.
- `results/eval_outputs.csv`: per-example outputs and metrics.
- `results/stat_tests.csv`: paired tests, effect sizes, CIs, FDR-adjusted results.
- `results/plots/`: generated figures.
- `REPORT.md`: full research report with interpretation and limitations.
