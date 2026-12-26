# Benchmark reporting checklist

Use this checklist when reporting libfca performance results.

## Record the setup

- Git commit and build profile.
- CPU model, operating system, and Rust version.
- Input dimensions, output dimensions, and frame count.
- Rule or shader used, such as scale2x, fuzzy, xbr, or an mpv GLSL shader.
- Whether AVX2 and the temporal tile cache were active.

## Report the result

- Include the exact benchmark command.
- Run the benchmark more than once and report the median or range.
- Note any background load that could affect timing.
- Compare only results from the same input, dimensions, rule, and build profile.

Do not publish private video files when sharing a slow case. Use a short sample that can be shared, or describe the dimensions and content type instead.
