# Cloned Repositories

## 1) ctrl-sum
- URL: https://github.com/salesforce/ctrl-sum
- Purpose: controllable summarization baseline (keywords/prefix control)
- Location: `code/ctrl-sum/`
- Key files:
  - `scripts/preprocess.py`
  - `scripts/generate_bart.py`
  - `scripts/train_bart.sh`
- Notes:
  - Paper-aligned implementation for CTRLsum.
  - Includes pretrained checkpoint links and HF usage path.
  - Depends on older fairseq commit and PyTorch; some scripts assume multi-GPU training.

## 2) function_vectors
- URL: https://github.com/ericwtodd/function_vectors
- Purpose: official code for extracting and evaluating function vectors in LLMs
- Location: `code/function_vectors/`
- Key files:
  - `src/eval_utils.py`
  - `src/extract_utils.py`
  - `src/intervention_utils.py`
  - `notebooks/fv_demo.ipynb`
- Notes:
  - Directly relevant to hypothesis transfer from simple tasks to summarization.
  - Environment specified via `fv_environment.yml` (conda-based in upstream docs).

## 3) representation-engineering
- URL: https://github.com/andyzoujm/representation-engineering
- Purpose: official RepE framework for reading/controlling latent representations
- Location: `code/representation-engineering/`
- Key files:
  - `repe/` package
  - `examples/`
  - `repe_eval/`
- Notes:
  - Provides `rep-reading` and `rep-control` pipelines compatible with transformers.
  - Good scaffold for adapting latent control to summarization attribute steering.

## 4) CAA
- URL: https://github.com/nrimsky/CAA
- Purpose: contrastive activation addition steering pipelines/evaluation
- Location: `code/CAA/`
- Key files:
  - `generate_vectors.py`
  - `prompting_with_steering.py`
  - `normalize_vectors.py`
  - `plot_results.py`
- Notes:
  - Layer-wise steering experiments, vector normalization, and evaluation scripts.
  - Includes behavior datasets and A/B evaluation workflows.

## 5) activation_steering
- URL: https://github.com/cma1114/activation_steering
- Purpose: practical exploratory steering experiments and analysis notebooks
- Location: `code/activation_steering/`
- Key files:
  - `enhanced_hooking.py`
  - `steering-honesty.ipynb`
  - `plot_steering_scores.ipynb`
- Notes:
  - Useful implementation ideas for activation capture/injection and evaluation design.

## Feasibility Notes
- No user-specified `code_references` were provided in the topic spec; above repos were selected as directly relevant baselines/implementations.
- Quick validation completed by reading repository READMEs and identifying runnable entry points.
- Full execution of each repo was not attempted in this phase to avoid conflicting environment constraints and heavyweight model requirements.
