## Motivation & Novelty Assessment

### Why This Research Matters
Summarization is a high-impact LLM function used in research, journalism, and enterprise workflows, where users need control over properties like length, extractiveness, and coverage without extensive prompt engineering. If latent function vectors can reliably steer these properties, summarization control could become more robust, reusable, and model-internal rather than prompt-fragile. This also provides a route to interpret what default summarization constraints aligned LLMs implicitly apply.

### Gap in Existing Work
Prior function-vector work primarily validates simple in-context transformations (e.g., translation, antonyms, factual mappings), not long-form generation tasks with competing objectives. Controllable summarization literature focuses on explicit prompt/token conditioning or iterative refinement, but does not connect control behavior to compact causal activation directions in the style of function vectors. Existing steering work (ActAdd/CAA/RepE) shows broad behavior control but lacks a focused analysis of default summarization constraints.

### Our Novel Contribution
We test whether function-vector style interventions generalize to summarization on real datasets and real LLM APIs by deriving vectors from contrastive summarization demonstrations. We additionally decode candidate default constraints (brevity, extractiveness, coverage emphasis) by measuring baseline outputs and then probing whether learned vectors move outputs along these axes in predictable directions.

### Experiment Justification
- Experiment 1: Establish baseline summarization behavior and default constraints (needed to define what “default summarization constraints” means quantitatively).
- Experiment 2: Build summarization function vectors from contrastive demonstrations and apply steering (tests generalization of function vectors to complex generation).
- Experiment 3: Compare vector steering against prompt-only explicit control (tests whether vectors add controllability beyond instruction prompts).
- Experiment 4: Cross-dataset transfer and layer/strength ablation (tests whether vectors encode reusable constraints rather than overfitting one setting).

## Research Question
Can function vectors be generalized from simple in-context tasks to summarization, and can these vectors reveal default summarization constraints that aligned LLMs implicitly follow?

## Background and Motivation
Function vectors identify task-carrying activation directions from demonstrations and causally intervene at inference. Summarization adds complexity: long-context compression, factuality risk, and tension between brevity and coverage. Demonstrating function-vector transfer here would broaden mechanistic control methods and may expose latent policy priors from pretraining + alignment.

## Hypothesis Decomposition
- H1 (Generalization): Activation vectors derived from contrastive summarization demonstrations can steer summary attributes (length, extractiveness, coverage) significantly versus no intervention.
- H2 (Interpretability): The direction of change induced by each vector is consistent with its construction contrast (e.g., “short-minus-long” decreases output length).
- H3 (Incremental Control): Vector steering improves attribute compliance over prompt-only baseline at comparable quality.
- H4 (Partial Transfer): Steering effects transfer from CNN/DailyMail to XSum and SAMSum but attenuate under domain shift.

Independent variables:
- Steering condition: none, prompt-only, vector-steered.
- Constraint type: short/long, extractive/abstractive, high/low coverage emphasis.
- Dataset: CNN/DailyMail, XSum, SAMSum.
- Steering strength: alpha values (e.g., 0.0, 0.5, 1.0, 1.5).

Dependent variables:
- ROUGE-1/2/L, BERTScore.
- Constraint metrics: length ratio, extractive fragment density, source coverage proxy.
- Compliance rate: percent outputs satisfying target attribute thresholds.

Success criteria:
- Significant compliance gains for vector steering vs no-steer and prompt-only (p < 0.05 with effect sizes).
- Quality degradation bounded (ROUGE-L drop <= 5% relative for successful control settings).
- Consistent signed effect across datasets for at least two constraint dimensions.

Alternative explanations to rule out:
- Prompt wording alone causes all observed effects.
- Effects are due to temperature randomness.
- Apparent gains come from quality collapse (trivial short summaries).

## Proposed Methodology

### Approach
Use real LLM API summarization outputs and infer compact summary-level “function vectors” in embedding space from contrastive demonstration pairs (e.g., short-vs-long target summaries on same documents). At inference, steer generation by augmenting prompt context with nearest-neighbor exemplar retrieval along these vector directions, and evaluate whether this behaves as function-vector-like controllability proxy under black-box APIs.

Rationale: True internal activation injection is unavailable on proprietary APIs, so we operationalize a practically equivalent representation-steering test with measurable vector directions and controlled interventions while keeping real-model behavior central.

### Experimental Steps
1. Prepare datasets and sample fixed evaluation subsets from CNN/DailyMail, XSum, SAMSum.
   Rationale: diverse summarization regimes and tractable cost.
2. Collect baseline summaries from a real API model under controlled decoding settings.
   Rationale: quantify default constraints before interventions.
3. Construct contrastive vector sets from paired summaries (short vs long, extractive vs abstractive prompts) using embedding differences.
   Rationale: instantiate function-like directions for each constraint.
4. Build steering prompts using direction-selected exemplars and explicit vector polarity.
   Rationale: test controllability induced by learned vectors.
5. Run prompt-only and vector-steered conditions on identical examples.
   Rationale: isolate incremental contribution of vectors.
6. Evaluate quality and compliance; run significance tests and effect-size analysis.
   Rationale: rigorous support/refutation of hypotheses.
7. Perform error analysis and transfer checks across datasets.
   Rationale: examine robustness and limitations.

### Baselines
- No-control summarization prompt.
- Prompt-only control instructions (short/long, extractive/abstractive, coverage-focused).
- Vector-steered + same control instruction.

### Evaluation Metrics
- ROUGE-1/2/L: overlap quality against references.
- BERTScore F1: semantic similarity robustness to paraphrase.
- Length ratio: generated tokens / reference tokens.
- Extractiveness: fraction of generated n-grams appearing in source.
- Coverage proxy: proportion of top source keywords appearing in summary.
- Compliance rate: threshold-based pass rate per attribute.

### Statistical Analysis Plan
- Primary paired comparisons: vector-steered vs prompt-only, vector-steered vs no-control.
- Tests: paired t-test for approximately normal paired deltas; Wilcoxon signed-rank as non-parametric check.
- Confidence intervals: bootstrap 95% CI over mean deltas.
- Effect sizes: Cohen’s d for paired deltas; Cliff’s delta for robustness.
- Multiple comparisons: Benjamini-Hochberg FDR control at q=0.05.
- Significance threshold: adjusted p < 0.05.

## Expected Outcomes
Supportive evidence:
- Clear monotonic control with steering strength for targeted attributes.
- Higher compliance than prompt-only with modest quality trade-off.
- Transfer of at least one vector family across datasets.

Refuting evidence:
- No measurable improvement over prompt-only.
- Effects inconsistent in sign with contrast definition.
- Severe quality degradation that invalidates control utility.

## Timeline and Milestones
- M1 (Planning complete): 20-30 min.
- M2 (Env + data checks + API wiring): 20-30 min.
- M3 (Baseline and vector construction scripts): 45-60 min.
- M4 (Main experiment runs): 60-90 min.
- M5 (Analysis + report generation): 45-60 min.
- Buffer (debugging/retries): 25% of total runtime.

## Potential Challenges
- API availability/rate limits: use retries, caching, and bounded sample sizes.
- Cost growth: start with pilot subset and scale only after validation.
- Black-box API limits for true activation injection: explicitly frame method as representation-space proxy and discuss limitation.
- Metric instability on small subsets: use bootstrap CIs and multiple seeds.

## Success Criteria
- Completed, reproducible pipeline in `src/` with saved outputs in `results/`.
- Real-model experiments run across at least two datasets and three control settings.
- Statistical analysis with CIs/effect sizes and explicit hypothesis verdicts.
- `REPORT.md` with actual tables/plots and documented limitations.
