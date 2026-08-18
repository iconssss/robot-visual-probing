# Results and interpretation

## Protocol

The approved LeRobot ALOHA simulated-transfer-cube human dataset supplies aligned 480×640 top-camera RGB, 14-D observation state, and 14-D action at 50 Hz. To stay within the temporary-project budget, the main study used 20 complete episodes, sampled every five frames (1,600 aligned examples). Episodes `[1, 5, 11, 17]` form a fixed four-episode validation set; all other selections come only from the remaining 16-episode train pool.

Both encoders were frozen. ImageNet ResNet18 and DINOv2 ViT-S/14 each feed the same 512→256 GELU MLP; state is normalized using train statistics. Conditions use AdamW, 1,200 updates, and matched random seed / episode subset wherever encoders are compared.

## Main and ablation results

| Encoder | Input | Train episodes | Val MSE | Val MAE |
| --- | --- | ---: | ---: | ---: |
| — | state only | 16 | 0.00303 | 0.02178 |
| ResNet18 | image only | 16 | 0.01005 | 0.05135 |
| ResNet18 | image + state | 16 | 0.00581 | 0.04085 |
| DINOv2 ViT-S/14 | image only | 16 | 0.02897 | 0.10807 |
| DINOv2 ViT-S/14 | image + state | 16 | **0.00361** | **0.02980** |

![Input ablation](../results/figures/input_ablation_mae.png)

The state-only baseline is especially strong. In this single-step simulated demonstration distribution, state and action are tightly related; it prevents an exaggerated conclusion about vision. Adding DINO features improved this particular probe relative to ResNet features, but image-only DINO was the weakest visual condition. The defensible conclusion is that fusion quality is task- and representation-dependent, and state remains essential here.

## Data efficiency: matched episode subsets

For every seed, ResNet and DINO used the identical subset. 2 and 4 episode regimes use eight sampled subsets; 8 and 16 episode regimes use five. The table reports mean ± standard deviation **across subsets**, not a claim of population uncertainty across new robot environments.

| Train episodes (% pool) | ResNet MAE | DINO MAE | ResNet MSE | DINO MSE |
| ---: | ---: | ---: | ---: | ---: |
| 2 (12.5%) | 0.08083 ± 0.00705 | 0.07010 ± 0.01182 | 0.01815 ± 0.00211 | 0.01398 ± 0.00395 |
| 4 (25%) | 0.06512 ± 0.00594 | 0.04487 ± 0.00418 | 0.01369 ± 0.00249 | 0.00679 ± 0.00108 |
| 8 (50%) | 0.05119 ± 0.00254 | 0.03194 ± 0.00163 | 0.00890 ± 0.00104 | 0.00398 ± 0.00038 |
| 16 (100%) | 0.04105 ± 0.00065 | 0.02812 ± 0.00081 | 0.00581 ± 0.00020 | 0.00337 ± 0.00013 |

![Data efficiency](../results/figures/data_efficiency_mae.png)

This pattern is consistent with DINO features being more sample-efficient on this controlled task. It is not proof that DINOv2 dominates across robot embodiments, cameras, tasks, or closed-loop evaluation.

## Per-dimension error

![Per-action-dimension MAE](../results/figures/per_action_dimension_mae.png)

Performance varies substantially by action dimension. For example, dimension 6 has similar error for both encoders (about 0.091–0.092), whereas DINO improves several other dimensions. Aggregate MAE alone would conceal that heterogeneity.

## Exploratory extensions

| Extension | ResNet MAE | DINO MAE | Interpretation boundary |
| --- | ---: | ---: | --- |
| Four-frame mean-pooled features + state | 0.04449 | 0.03412 | Naive temporal averaging did not improve either encoder over its single-frame result. It is not a dynamics test. |
| Brightness ×0.6, clean-trained fused probe | 0.05954 | 0.07058 | Both degrade; this single perturbation cannot establish robustness ranking. |

![Brightness perturbation](../results/figures/brightness_robustness_mae.png)

Full 50-episode clean/brightness/occlusion feature files were generated before the project stop condition but were deliberately **not** used to start more training once the protected π0.5 work resumed. They are not reported as experiments.

## Measurement omissions and reproducibility caveat

The planned latency and peak-VRAM measurements were not run as isolated benchmarks. The correct table entry is “not separately benchmarked,” rather than an inferred value from training telemetry. The DINO checkpoint conversion should also be re-run with a logged key-coverage report and exact package hashes before using these results in a publication. Both limitations are intentional disclosure, not hidden caveats.
