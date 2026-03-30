# Literature Review: Function Vectors for Summarization

## Review Scope

### Research Question
Can function vectors, originally demonstrated on relatively simple in-context tasks, be generalized to summarization, and can those vectors reveal default summarization constraints in LLMs?

### Inclusion Criteria
- Papers on function vectors, activation steering, or representation engineering in LLMs.
- Papers on controllable summarization or summarization constraint-following.
- Papers with practical methodology/datasets that can support follow-up experiments.

### Exclusion Criteria
- Unrelated generation tasks with no transfer path to summarization constraints.
- Purely non-neural or non-LLM summarization work lacking transferable mechanisms.

### Time Frame
- Primarily 2020-2025, plus one foundational summarization pretraining paper (PEGASUS, 2020).

### Sources
- arXiv direct PDFs
- Semantic Scholar (partial fallback due rate-limits)
- GitHub repositories linked to papers

## Search Log

| Date | Query | Source | Results | Notes |
|------|-------|--------|---------|-------|
| 2026-03-29 | function vectors summarization large language models | local paper-finder script | 0 | Script output empty in this environment |
| 2026-03-29 | multiple steering/summarization queries | arXiv API | blocked | HTTP 429 rate limit during session |
| 2026-03-29 | controllable summarization language models | Semantic Scholar API | 20 | Used as fallback seed list |
| 2026-03-29 | targeted known paper IDs | arXiv direct PDF | 10 PDFs | Successful download and integrity check |

## Screening Results

| Paper | Title Screen | Abstract Screen | Full-Text | Notes |
|------|-------------|-----------------|-----------|-------|
| 2310.15213 | Include | Include | Include (deep) | Core function-vector mechanism |
| 2308.10248 | Include | Include | Include (deep) | Activation engineering baseline |
| 2310.01405 | Include | Include | Include (deep) | RepE framework and controls |
| 2012.04281 | Include | Include | Include (deep) | Summarization control baseline |
| 2312.06681 | Include | Include | Include | CAA method + code |
| 2310.03473 | Include | Include | Include | Controllable multi-doc summarization |
| 2403.13780 | Include | Include | Include | Reference-less summarization objective |
| 2411.12460 | Include | Include | Include | Iterative controllability + failure analysis |
| 2203.02155 | Include | Include | Include | RLHF/alignment constraints context |
| 1912.08777 | Include | Include | Include | Strong summarization baseline |

## Key Papers

### Function Vectors in Large Language Models (2310.15213)
- Authors: Todd et al.
- Year: 2023/2024
- Source: ICLR 2024 (arXiv)
- Key Contribution: Identifies a compact causal representation (“function vector”) transported by specific attention heads and usable for task execution under intervention.
- Methodology: Causal mediation analysis to find task-carrying heads; construct vectors from mean head activations in ICL prompts; inject vectors into inference.
- Datasets Used: Synthetic and NLP ICL tasks (e.g., translation, antonyms, capitals, tense transforms).
- Results: Function-vector interventions improve zero-shot-like task behavior across many tasks/models, strongest in middle layers.
- Code Available: Yes (`code/function_vectors`)
- Relevance: Primary conceptual template for testing summarization-as-function representations.

### Steering Language Models With Activation Engineering (2308.10248)
- Authors: Turner et al.
- Year: 2023
- Source: arXiv
- Key Contribution: ActAdd framework for steering behavior by activation differences between contrastive prompts.
- Methodology: Build steering vectors from prompt pairs and inject at selected layers/positions.
- Results: Strong behavior steering (e.g., sentiment/detox in reported settings) with low overhead.
- Code Available: Partly via ecosystem repos (`code/activation_steering`, related implementations).
- Relevance: Practical intervention recipe for applying function-like vectors to summarization constraints.

### Representation Engineering (2310.01405)
- Authors: Zou et al.
- Year: 2023
- Source: arXiv
- Key Contribution: Representation-centric methods (RepReading/RepControl) for measuring and controlling high-level latent attributes.
- Methodology: Train/read latent directions for safety-relevant behaviors and intervene during generation.
- Results: Demonstrates broad controllability and interpretability leverage across multiple behavior domains.
- Code Available: Yes (`code/representation-engineering`)
- Relevance: Supplies general tools for decoding default summarization constraints from internal states.

### CTRLsum (2012.04281)
- Authors: He et al.
- Year: 2020
- Source: arXiv
- Key Contribution: Unified controllable summarization via keyword/prompt control tokens.
- Methodology: Conditional generation over source + control tokens; optional keyword tagger for uncontrolled use.
- Datasets Used: CNN/DailyMail, arXiv, BIGPATENT.
- Results: Competitive/strong summarization including uncontrolled setting.
- Code Available: Yes (`code/ctrl-sum`)
- Relevance: Direct baseline for explicit control constraints against which latent vector control can be compared.

### Controllable Multi-document Summarization with LLMs (2310.03473)
- Authors: Kurisinkel and Chen
- Year: 2023
- Source: arXiv
- Key Contribution: Coverage/coherence policy with LLM-based reward for controllable MDS.
- Methodology: Train extraction policy and use LLM refinement.
- Results: Competitive ROUGE and improved coherence in human evaluation.
- Code Available: Not clearly linked in paper metadata used here.
- Relevance: Adds control criteria (coverage/coherence) that can become targets for vector decoding.

### Exploring Iterative Controllable Summarization with LLMs (2411.12460)
- Authors: Do et al.
- Year: 2024
- Source: arXiv
- Key Contribution: Iterative framework for attribute alignment in summaries (length/topic/extractiveness/etc.).
- Methodology: Evaluates controllability with failure rate and average iteration count; guide-to-explain style refinement.
- Results: Improved attribute satisfaction and fewer iterations than comparator iterative approaches.
- Code Available: Not established in gathered artifacts.
- Relevance: Useful evaluation protocol for measuring whether vector interventions satisfy target constraints.

### Information-Theoretic Distillation for Reference-less Summarization (2403.13780)
- Authors: Ryu et al.
- Year: 2024
- Source: arXiv
- Key Contribution: Distillation objective for summarization quality without gold references.
- Relevance: Useful for evaluation when testing latent constraints without reference summaries.

### CAA / Steering Llama 2 via Contrastive Activation Addition (2312.06681)
- Authors: Rimsky et al.
- Year: 2023
- Source: arXiv
- Key Contribution: Contrastive activation vectors for behavior steering, plus layerwise evaluation.
- Code Available: Yes (`code/CAA`)
- Relevance: Concrete adaptation path to summarization-specific steering vectors.

### InstructGPT (2203.02155)
- Authors: Ouyang et al.
- Year: 2022
- Source: arXiv
- Key Contribution: RLHF shapes model behavior toward user preferences.
- Relevance: Explains likely source of “default summarization constraints” that may be decodable from vectors.

### PEGASUS (1912.08777)
- Authors: Zhang et al.
- Year: 2020
- Source: ICML/arXiv
- Key Contribution: Gap-sentence generation pretraining objective for summarization.
- Relevance: Strong baseline architecture/training signal for summarization experiments.

## Common Methodologies
- Activation-space intervention: Function vectors, ActAdd, CAA, RepControl.
- Contrastive prompt pairs: Common way to derive behavior directions in representation space.
- Conditional summarization control: CTRLsum-style explicit control tokens.
- Iterative refinement for constraints: Recent LLM summarization control methods.

## Standard Baselines
- Prompt-only control (instruction templates).
- CTRLsum (explicit token-level control).
- Uncontrolled summarization baselines (BART/PEGASUS-like pipelines).
- No-intervention decoding from same backbone model.

## Evaluation Metrics
- Summarization quality: ROUGE (1/2/L), optional BERTScore.
- Constraint compliance: attribute-specific pass rate (length/topic/extractiveness), failure rate.
- Iterative efficiency: average iteration count to satisfy control constraints.
- Factuality/safety checks: reference-less factuality proxies where available.

## Datasets in the Literature
- CNN/DailyMail: standard news summarization benchmark.
- XSum: highly abstractive single-sentence summaries.
- SAMSum: dialogue summarization.
- arXiv / BIGPATENT (used in CTRLsum and prior summarization systems).

## Gaps and Opportunities
1. Most function-vector work is not on long-form summarization tasks.
2. Limited direct evidence connecting latent vectors to explicit summarization constraints.
3. Need systematic mapping between internal vectors and human-interpretable control attributes.
4. Need robust evaluation separating summary quality from control compliance.

## Recommendations for Our Experiment
- Recommended datasets:
  - `cnn_dailymail` subset for fast prototyping and established ROUGE baselines.
  - `xsum` subset for high-abstraction stress test.
  - `samsum` for domain transfer (dialogue summarization).
- Recommended baselines:
  - Prompt-only constraint control.
  - CTRLsum-style explicit control baseline.
  - No-intervention model outputs.
- Recommended metrics:
  - ROUGE-L + ROUGE-1/2.
  - Attribute pass/failure rate and iteration count.
  - Optional factuality metric for consistency.
- Methodological considerations:
  - Start with fixed base model and layer sweep for vector injection.
  - Learn contrastive vectors from paired constraint prompts (e.g., short vs long summary; extractive vs abstractive).
  - Test whether learned vectors transfer across datasets and prompt styles.
  - Compare latent-vector control vs explicit control-token methods for same constraints.
