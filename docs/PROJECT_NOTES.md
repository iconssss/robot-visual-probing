# Project notes: from question to portfolio artifact

## 1. Why this is a useful embodied-AI project

Many representation papers report generic vision metrics or end-to-end policy success. This project deliberately isolates a more interviewable question: if the policy head is held fixed, what robot-action information is readily accessible from a frozen visual representation? The controlled design makes the comparison more meaningful than simply replacing a backbone inside a different policy.

The final artifact demonstrates four practical skills relevant to embodied AI work:

1. **Data discipline:** use episode-level splits so adjacent frames cannot leak across train and validation.
2. **Controlled evaluation:** lock the state input, target, probe capacity, optimizer, update count, validation episodes, and matched low-data subsets.
3. **Systems awareness:** work under a small storage budget and schedule GPU work without touching a concurrently running, high-priority checkpoint download.
4. **Scientific restraint:** retain state-only and image-only controls, report variance, per-dimension error, and negative/ambiguous results.

## 2. Data path and budget

Project 1 data was intentionally unavailable. A read-only residual scan did not provide a suitable aligned supervised set, so the approved fallback was a small public LeRobot source. The selected revision has 50 episodes / 20,000 frames; the main probe extracted 20 episodes and every fifth frame. Models and data were acquired only after the dataset/schema/size report was approved.

The main cache was far below the 500 MB rule. Frozen features were preferred to retaining a large image cache. The repository intentionally contains only CSV aggregates and figures; it omits data, extracted features, model weights, and environments.

## 3. What was actually compared

```text
RGB image ── frozen visual encoder ── visual feature ┐
                                                     ├─ 512→256 GELU MLP ─ 14-D action
proprioceptive state ── normalization ───────────────┘
```

For image-only, the state branch is omitted. For state-only, no encoder is used. This matters: an image-only result establishes only predictive association in the demonstration distribution. It never justifies discarding state in a robot controller.

## 4. Why the data-efficiency experiment is stronger than one final score

A single 100% result confounds representation quality with the accidental choice of training episodes. The data-efficiency study therefore fixes validation episodes and repeatedly samples entire training episodes. Each sampled subset is handed to both encoders. The mean describes expected performance across the sampled subsets; the standard deviation exposes subset sensitivity, especially in the two-episode regime.

The requested 10/25/50/100% schedule became 12.5/25/50/100% because a 16-episode train pool cannot supply exactly 10% while preserving complete episodes. This is documented rather than silently rounding frames or violating the split rule.

## 5. Engineering record

The short experiment encountered and resolved three normal implementation issues:

- A ResNet classifier-removal ordering error was caught before main metrics were accepted.
- Frozen-feature dtype mixing (half/float) was normalized at the probe boundary.
- NumPy scalar serialization was normalized before saving JSON results.

The incident record is useful in an interview because it shows validation habits: inspect tensor shape/dtype, save structured outputs, and avoid trusting an apparently successful run without checking the evaluation artifacts.

## 6. How to make a stronger follow-up study

The next scientific step is not another large backbone. It is a better controlled protocol:

- run the same matched-subset study on a second task or embodiment;
- report explicit DINO conversion coverage, software versions, and preprocessing hashes;
- benchmark encoder-only throughput and peak memory with warm-up and fixed batch sizes;
- use temporal models with equal parameter budgets instead of untrained mean pooling;
- assess robustness across several prespecified perturbation severities;
- where access permits, add closed-loop success rate while maintaining open-loop probe diagnostics.

## 7. Reproduction checklist

1. Create a new isolated environment; never install into or change the OpenPI runtime.
2. Pin the dataset revision and model source hashes.
3. Verify image/state/action alignment and dimensions from metadata.
4. Choose validation episodes before inspecting model results.
5. Fit state/action normalization on training rows only.
6. Freeze encoders, set eval mode, and verify no encoder gradients are stored.
7. For every data fraction, sample episode IDs once per seed and reuse them for both encoders.
8. Log full state-dict conversion coverage, seeds, latency warm-up protocol, VRAM peak, and per-dimension errors.
9. Export aggregate CSVs and regenerate plots using `scripts/plot_results.py`.
