# Dataset Candidate for Approval

## Proposed source

- **Name:** `lerobot/aloha_sim_transfer_cube_human`
- **Primary source:** Hugging Face LeRobot dataset repository
- **Pinned revision:** `6a43d500f101255823a9d2b9dc244eeb01a2cd31`
- **License:** MIT

## Why this is the MVP candidate

This is a compact, real robot-imitation dataset with 50 episodes and 20,000 frames. It has an episode identifier, aligned state/action labels, and video observations; therefore it supports an episode-level split without frame leakage. The 69.9 MB full repository is below even the intended small-subset budget, so downloading its complete 50-episode corpus is safer and more reproducible than attempting fragile shard surgery.

## Intended supervised schema

| Role | Key / shape |
|---|---|
| RGB image | `observation.images.top`, `[3, 480, 640]` |
| Proprioception | `observation.state`, `[14]` |
| Target | first/current item of `action`, `[14]` |
| Split unit | `episode_index`, values 0–49 |
| Time | 50 FPS; 400 frames / episode |

## Controlled subset and split

Use all 50 episodes initially: 40 fixed train episodes and 10 fixed validation episodes, selected with seed 42. If runtime or data decoding proves unexpectedly expensive, retain the same protocol with a fixed 20-episode subset (16 train / 4 validation), chosen before training both backbones.

## Incremental storage projection

| Item | Estimate |
|---|---:|
| Dataset, full 50 episodes | 69.9 MB |
| ResNet18 ImageNet weight | ~45 MB |
| DINOv2 ViT-S/14 weight | ~330–350 MB |
| Code, logs, plots, CSV | <100 MB |
| Default online-feature mode | 0 MB cache |
| **Planned total before any environment work** | **~550–570 MB** |

This leaves the project comfortably below the 1–2 GB target. If an isolated environment is necessary, its resolved size must be measured and separately approved before installation.

## Safety protocol

Immediately before download and before every GPU job: confirm the protected OpenPI downloader remains alive, GPU state is known, and shared disk has adequate free space. No download, cache, environment change, or remote project directory may be created until approval.
