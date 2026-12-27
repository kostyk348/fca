# Reporting benchmark results

Benchmark numbers are only useful when someone else can repeat the run. When you share results for libfca, please include the details below.

## Machine and build

- CPU model, and whether AVX2 was used.
- Operating system and Rust version.
- Build profile and any feature flags, such as the `simd` feature.
- Whether the run used the library, the `fca` CLI, or the mpv shader.

## Input and settings

- Source resolution, frame rate, and content type, such as anime, old video, or pixel art.
- Mode used: `scale2x`, `fuzzy`, or `xbr`, plus the exact variant.
- Bit depth, and whether the temporal tile cache was enabled.
- Number of frames measured, and whether warm up frames were excluded.

## Results

- Time per frame and frames per second, not only a single best run.
- The exact command or benchmark name, for example `cargo bench`.
- A note on output quality if you compare modes, since speed alone does not show artefacts.

A short table with one row per mode makes comparisons much easier to review.
