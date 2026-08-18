# Project memory

## Purpose and boundary

Build a 2–3 day, storage-bounded robot visual representation probe suitable for an embodied-AI portfolio. It compares frozen ImageNet ResNet18 and frozen DINOv2 ViT-S/14 for single-step action regression; it is not a closed-loop policy benchmark.

## Non-negotiable operating constraints

- Remote shared storage: `/root/shared-nvme`.
- The OpenPI `pi05_droid` checkpoint transfer is higher priority. Never alter its code, environment, cache, checkpoint, downloader, watchdog, or `.partial` files.
- Never restore Project 1 data or recreate its large dataset.
- New data/weights need prior approval; total temporary-project footprint target is 1–2 GB, hard cap 3 GB.
- Do not run a new GPU extension after the protected checkpoint download becomes active/completes; save the current short work and release GPU.

## Data decision and actual run

- A read-only residual scan found only a 0.43 MB MP4, 0.97 MB GIF, and summary JSON—insufficient for aligned supervision.
- Approved fallback: `lerobot/aloha_sim_transfer_cube_human`, revision `6a43d500f101255823a9d2b9dc244eeb01a2cd31`.
- Schema: `observation.images.top` RGB 480×640, 14-D `observation.state`, 14-D `action` at 50 Hz.
- Main probe subset: 20 complete episodes, every fifth frame = 1,600 aligned samples. Validation episodes fixed as `[1, 5, 11, 17]`; 16 episodes remained in the train pool.
- Frozen ResNet18 and DINOv2 ViT-S/14 fed the same 512→256 GELU MLP, AdamW at 3e-4, 1,200 steps.

## Completed outputs

- Main fused, image-only, and state-only ablations.
- Matched-subset data efficiency: 2/4/8/16 episodes, 8/8/5/5 repeats.
- Per-action-dimension MAE, an exploratory four-frame mean pooling test, and one brightness ×0.6 probe.
- Aggregated CSVs, reproducible plots, README, result interpretation, detailed notes, and interview Q&A are committed-ready locally.

## Result guardrails

- DINO fused probe is lower MAE than ResNet under this small controlled setup, including the sampled low-data regimes.
- State-only is a strong baseline; never claim vision replaces proprioception.
- Do not claim robustness from a single brightness shift, dynamics learning from feature distances/mean pooling, or closed-loop policy gains from open-loop action metrics.
- Latency/peak VRAM were not separately benchmarked. DINO conversion key coverage should be explicitly logged before a publication-grade rerun.

## Current handoff state (2026-08-18)

- No more remote GPU experiments should be launched for this project.
- The latest monitor found the watchdog and a resumed π0.5 downloader alive; GPU was idle and shared storage had 20 GB free.
- Local repository contains no source data, model weights, caches, OpenPI assets, or secrets.
- Local Git repository has been initialized but needs a configured author identity and a GitHub CLI/API path before commit/push/PR workflow can complete.
