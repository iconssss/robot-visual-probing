# Data Discovery Protocol

## Goal

Find a small, structured robot dataset suitable for `(RGB image_t, proprioception_t) -> action_t` without restoring Project 1 or materially consuming shared resources.

## Accepted residual data

- Small LeRobot metadata plus associated episode image/video files.
- Evaluation trajectories with aligned image, state, and action records.
- JSON/JSONL/Parquet trajectory records accompanied by image frames or video and timestamps.

## Reject

- Image-only video without aligned state/action labels.
- Records with no reliable episode identifier.
- Any candidate requiring reconstruction of a large Project 1 dataset.
- Anything stored in, or coupled to, OpenPI checkpoint/cache directories.

## Before any download

Report source, episode count, incremental size, exact schema, partial retrieval method, storage projection, and suitability for the controlled probe. Synthetic data is only a sanity check and cannot support the main robotics conclusion.
