# Residual Data Report

**Inspection time:** 2026-08-17 21:54 CST
**Method:** read-only; OpenPI runtime, conda environments, and caches excluded.

## Result

No trainable residual supervised dataset is available. The only relevant artifacts are a 400-frame top-camera MP4/GIF and JSON summaries from a prior smoke test. They identify one ALOHA episode but do not contain the aligned image frames, state vectors, and actions required to construct `(image_t, state_t) -> action_t` training pairs.

## Useful provenance recovered

| Field | Value |
|---|---|
| Dataset | `lerobot/aloha_sim_transfer_cube_human` |
| Revision | `6a43d500f101255823a9d2b9dc244eeb01a2cd31` |
| Episode example | 0, 400 frames, 50 FPS |
| Camera key | `observation.images.top` |
| Image shape | `[3, 480, 640]` |
| State key / dimension | `observation.state`, 14 |
| Action dimension | 14; original loader returns chunks `[100, 14]` |
| Probe target | current single action, shape `[14]` |

## Decision

The residual artifacts are useful as schema evidence only and must not be treated as training data. The next permitted action is a metadata-only check of the public source to estimate a minimal episode subset. No dataset or model download is authorized yet.
