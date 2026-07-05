# TRUST-LLM: Conformally Calibrated Hallucination Detection

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-red?logo=pytorch" />
  <img src="https://img.shields.io/badge/Transformers-4.x-yellow?logo=huggingface" />
  <img src="https://img.shields.io/badge/Platform-Kaggle%20GPU-20beff?logo=kaggle" />
  <img src="https://img.shields.io/badge/Model-Mistral--7B--4bit-purple" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

> A split-conformal calibration study of LLM hallucination detection, benchmarking four uncertainty-scoring methods across in-domain, adversarial, and domain-shifted question answering, with a covariate-shift mitigation attempt and a mechanistic concept-drift diagnosis of why it fails. Fully reproducible on a 4-bit-quantized 7B model across two free-tier T4 GPUs.

---

## Table of Contents

- [Overview](#overview)
- [Research Question](#research-question)
- [Dataset](#dataset)
- [Uncertainty Scoring Methods](#uncertainty-scoring-methods)
- [Conformal Calibration](#conformal-calibration)
- [Results Summary](#results-summary)
- [Domain-Shift Mitigation](#domain-shift-mitigation)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Notebook](#notebook)
- [Paper](#paper)
- [Citation](#citation)
- [License](#license)

---

## Overview

This project examines whether a large language model's uncertainty can be converted into a provable, calibrated guarantee rather than an uncalibrated confidence score. Most hallucination-detection work reports threshold-free ranking metrics such as AUROC; this project instead applies split conformal prediction to produce a formal trust region: a threshold with a finite-sample guarantee on how often a "trustworthy" flag is wrong.

The study covers:

- Four uncertainty-scoring methods: negative log-probability, token entropy, semantic entropy (embedding-based clustering), and self-consistency
- Split-conformal calibration: a formally guaranteed trust region calibrated on TriviaQA at alpha = 0.10
- Adversarial and domain-shift stress testing: TruthfulQA (hallucination-adversarial), NQ-Open, and MedMCQA (topic and task-format shift)
- A mitigation attempt: importance-weighted conformal calibration (covariate-shift correction), and a diagnostic explaining why it fails
- A budget-compute framing: the entire pipeline runs on a 4-bit-quantized 7B model across two Kaggle T4 GPUs, with no fine-tuning

---

## Research Question

Can we give LLM-generated answers a statistically valid trust region — a calibrated guarantee that the true answer is covered with probability at least 1 minus alpha — rather than relying on a raw, uncalibrated confidence score?

A second question follows directly: once that guarantee is calibrated on one dataset, does it survive contact with an adversarial benchmark and with realistic domain or format shift, and if it breaks, can a standard shift-correction technique repair it?

---

## Dataset

| Split | Role | Size |
|---|---|---:|
| TriviaQA (rc.nocontext) | Split-conformal calibration | 300 |
| TriviaQA (rc.nocontext) | In-domain held-out test | 200 |
| TruthfulQA (generation) | Adversarial, hallucination-prone OOD test | 200 |
| NQ-Open | Domain-shift test (open QA, different topical distribution) | 200 |
| MedMCQA | Domain-shift test (medical domain and multiple-choice format shift) | 200 |
| **Total** | | **1,100** |

All splits are drawn with a fixed seed (42) and are disjoint from the calibration set.

---

## Uncertainty Scoring Methods

| Method | Signal Type | Cost |
|---|---|---:|
| Negative Log-Probability | Single-pass, token-level | Free (greedy decode) |
| Token Entropy | Single-pass, token-level | Free (greedy decode) |
| Semantic Entropy | Sampling-based, meaning-clustered | 5x generations + embeddings |
| Self-Inconsistency | Sampling-based, surface-string agreement | 5x generations |

**Model:** Mistral-7B-Instruct-v0.3, loaded in 4-bit (NF4, double quantization, bfloat16 compute), sharded across two NVIDIA T4 GPUs. No fine-tuning; inference only.

**Semantic entropy** clusters M = 5 stochastic samples (T = 0.7, top-p = 0.9) by cosine similarity over `all-MiniLM-L6-v2` sentence embeddings (similarity ≥ 0.85 merge threshold), then computes entropy over cluster proportions, normalized by log(M):

```python
u_sem(x) = -sum(p_i * log(p_i)) / log(M),   p_i = |cluster_i| / M
```

---

## Conformal Calibration

Given a calibration set restricted to correctly-answered questions, the finite-sample-corrected empirical quantile is computed as:

```python
tau = Quantile(
    {u(x) : x in D_calib, Correct(x) = 1},
    ceil((n + 1) * (1 - alpha)) / n
)
```

Flagging `u(x) > tau` as untrustworthy then satisfies `P(u(x) > tau | Correct(x) = 1) <= alpha`, a distribution-free coverage guarantee under exchangeability (Vovk et al., 2005; Bates et al., 2023). Alpha = 0.10 (target coverage at least 0.90) is used throughout, calibrated once on TriviaQA and applied unchanged to every test condition.

---

## Results Summary

### Coverage, AUROC, and Detection Utility Across All Conditions

| Method | Condition | Coverage | AUROC | F1 | Flag Rate |
|---|---|---:|---:|---:|---:|
| Neg. Log-Prob | TriviaQA (in-domain) | 0.944 | 0.791 | 0.452 | 0.135 |
| Neg. Log-Prob | TruthfulQA (OOD) | 0.806 | 0.743 | 0.649 | 0.450 |
| Neg. Log-Prob | Natural Questions (shift) | 0.877 | 0.661 | 0.411 | 0.225 |
| Neg. Log-Prob | MedMCQA (shift) | 0.968 | 0.548 | 0.050 | 0.030 |
| Token Entropy | TriviaQA (in-domain) | 0.930 | 0.835 | 0.424 | 0.140 |
| Token Entropy | TruthfulQA (OOD) | 0.742 | 0.763 | 0.699 | 0.515 |
| Token Entropy | Natural Questions (shift) | 0.831 | 0.660 | 0.439 | 0.260 |
| Token Entropy | MedMCQA (shift) | 0.968 | 0.553 | 0.025 | 0.025 |
| Semantic Entropy | TriviaQA (in-domain) | 0.930 | 0.709 | 0.386 | 0.130 |
| Semantic Entropy | TruthfulQA (OOD) | 0.968 | 0.755 | 0.373 | 0.200 |
| Semantic Entropy | Natural Questions (shift) | 0.908 | 0.591 | 0.321 | 0.165 |
| Semantic Entropy | MedMCQA (shift) | 0.960 | 0.491 | 0.049 | 0.035 |
| Self-Inconsistency | TriviaQA (in-domain) | 0.937 | 0.770 | 0.447 | 0.140 |
| Self-Inconsistency | TruthfulQA (OOD) | 0.581 (below target) | 0.702 | 0.826 (best) | 0.705 |
| Self-Inconsistency | Natural Questions (shift) | 0.692 (below target) | 0.659 | 0.697 (best) | 0.515 |
| Self-Inconsistency | MedMCQA (shift) | 0.944 | 0.509 | 0.048 (worst) | 0.045 |

Target coverage is 0.90 (alpha = 0.10). Rows marked "below target" fall short of this bound.

### Key Findings

- Coverage and detection utility move in opposite directions under shift. Self-inconsistency is the best hallucination detector on TruthfulQA (F1 = 0.826) while having the worst coverage violation (0.581 against a 0.90 target), and is the safest method on MedMCQA (coverage 0.944) while being nearly non-functional as a detector (F1 = 0.048).
- AUROC alone hides this trade-off. On TruthfulQA, AUROC ranks self-inconsistency (0.702) below token entropy (0.763) and log-probability (0.743), the opposite of what calibrated F1 shows.
- The domain-shift failure is a concept shift, not a covariate shift (see below). Within-domain AUROC collapses to chance level (approximately 0.5) uniformly across all four methods on MedMCQA.
- Compute budget: 1,100 questions times 6 generations (6,600 total) completed in under three hours on a single Kaggle T4x2 session, with no fine-tuning.

---

## Domain-Shift Mitigation

Importance-weighted conformal calibration (Tibshirani et al., 2019) is tested as a mitigation: calibration points are reweighted by a density ratio estimated from a logistic-regression domain classifier over question embeddings.

| Method | Coverage (original) | Coverage (weighted) | Delta F1 |
|---|---:|---:|---:|
| **Natural Questions** (separability AUROC = 0.987) | | | |
| Neg. Log-Prob | 0.877 | 0.815 | +0.042 |
| Token Entropy | 0.831 | 0.800 | +0.012 |
| Semantic Entropy | 0.908 | 0.815 | +0.139 |
| Self-Inconsistency | 0.692 | 0.692 | +0.000 |
| **MedMCQA** (separability AUROC = 1.000) | | | |
| Neg. Log-Prob | 0.968 | 0.968 | +0.000 |
| Token Entropy | 0.968 | 0.968 | +0.000 |
| Semantic Entropy | 0.960 | 0.960 | +0.000 |
| Self-Inconsistency | 0.944 | 0.944 | +0.000 |

The mitigation does not restore coverage, despite well-behaved importance weights (the top five weights account for only 6.6 to 13.2 percent of total mass; effective-sample-size ratios of 0.68 and 0.38). The following diagnostic explains why:

| Method | TriviaQA AUROC | MedMCQA AUROC | Drop |
|---|---:|---:|---:|
| Neg. Log-Prob | 0.747 | 0.548 | +0.199 |
| Token Entropy | 0.765 | 0.553 | +0.213 |
| Semantic Entropy | 0.714 | 0.491 | +0.223 |
| Self-Inconsistency | 0.712 | 0.509 | +0.202 |

Within-domain AUROC — score versus correctness, measured inside a single domain — collapses to chance level uniformly across every method on MedMCQA. This indicates a concept shift, where the score-correctness relationship itself breaks, rather than a covariate shift, where only the question distribution changes. This distinction explains why a covariate-shift correction cannot repair the coverage gap here.

---

## Repository Structure

```
trust_llm_outputs/
|
├── trust_llm_pipeline.ipynb        Full end-to-end pipeline (Kaggle, T4x2)
|
├── Report.tex                      IEEE-style LaTeX paper source
├── Report.pdf                      Compiled paper
|
├── figures/
|   ├── coverage_across_domain_shift.png / .pdf
|   └── f1_across_domain_shift.png / .pdf
|
├── results/
|   ├── 00_config_snapshot.json
|   ├── 01_dataset_summary.json
|   ├── 02_sampling_run_summary.json
|   ├── 03_scoring_summary.json
|   ├── 04_conformal_calibration_results.json
|   ├── 05_domain_shift_dataset_summary.json
|   ├── 06_domain_shift_sampling_summary.json
|   ├── 07_domain_shift_scoring_summary.json
|   ├── 08_domain_shift_conformal_results.json
|   ├── 09_master_comparison_table.json
|   ├── 10_domain_shift_mitigation_results.json
|   └── table_main_results.tex
|
└── raw_generations/
    ├── calibration_trivia_qa.jsonl / _scored.jsonl
    ├── test_trivia_qa.jsonl / _scored.jsonl
    ├── test_truthful_qa.jsonl / _scored.jsonl
    ├── test_natural_questions.jsonl / _scored.jsonl
    └── test_medmcqa.jsonl / _scored.jsonl
```

---

## Getting Started

### Prerequisites

```bash
pip install transformers accelerate bitsandbytes datasets --break-system-packages
pip install sentence-transformers scikit-learn scipy --break-system-packages
pip install numpy matplotlib --break-system-packages
```

### Loading Calibration Results

```python
import json

with open("results/04_conformal_calibration_results.json") as f:
    conformal_results = json.load(f)["conformal_calibration_results"]

tau_semantic_entropy = conformal_results["semantic_entropy"]["calibration"]["tau"]
print(f"Calibrated tau (semantic entropy, alpha=0.10): {tau_semantic_entropy:.4f}")
```

### Loading Raw Generations

```python
import json

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

trivia_calib = read_jsonl("raw_generations/calibration_trivia_qa_scored.jsonl")
print(f"{len(trivia_calib)} scored calibration records")
print(trivia_calib[0]["question"], "->", trivia_calib[0]["greedy_answer"])
```

---

## Notebook

| Notebook | Description | Platform |
|---|---|---|
| [`trust_llm_pipeline.ipynb`](trust_llm_pipeline.ipynb) | Full pipeline: model loading, sampling, scoring, conformal calibration, domain-shift evaluation, mitigation, figures | Kaggle GPU (T4x2) |

The notebook is organized as a linear sequence of cells intended to be run top to bottom:

1. Environment setup, configuration, model loading (4-bit Mistral-7B)
2. Persistence utilities (`save_json`, `save_figure`, `append_jsonl`)
3. Dataset loading: TriviaQA, TruthfulQA
4. Stochastic sampling: greedy plus five temperature samples, resumable via `.jsonl` checkpoints
5. Scoring: correctness, semantic entropy, self-consistency, token entropy and log-probability
6. Split conformal calibration: tau per method at alpha = 0.10
7. Domain-shift datasets: NQ-Open, MedMCQA
8. Domain-shift sampling, scoring, and conformal evaluation
9. Comparison table and figures
10. Importance-weighted mitigation and concept-drift diagnostic
11. Output zipping for download

Note: the notebook is designed to run on Kaggle with a T4x2 accelerator and internet access enabled. An optional `HF_TOKEN` Kaggle secret enables gated models; otherwise it falls back automatically to the ungated Mistral-7B-Instruct-v0.3 used throughout this project.

---

## Paper

`Report.pdf` is an IEEE-conference-style write-up covering the full study: problem setup, uncertainty scoring methods, split-conformal calibration, the domain-shift evaluation protocol, the importance-weighting mitigation, and the concept-drift diagnosis, with all tables and figures generated directly from `results/`.

To recompile locally (MiKTeX or any TeX Live distribution):

```bash
pdflatex Report.tex
pdflatex Report.tex
```

Two passes are required to resolve cross-references, table numbers, and citation numbers.

---

## Citation

```bibtex
@misc{shreshth2026trustllm,
  author       = {Satwik Shreshth},
  title        = {{TRUST-LLM}: Conformally Calibrated Trust Regions for Hallucination Detection in Large Language Models},
  year         = {2026},
  howpublished = {\url{https://github.com/satwik-shreshth/trust-llm-conformal-hallucination-detection}}
}
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.