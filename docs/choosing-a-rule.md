# Choosing a rule

libfca ships several 2x upscaling rules. The right choice depends on the source material, so compare rules on a short clip before processing a full file.

## Starting points

- **Scale2x style rules**: a safe first try for clean pixel art and sharp edges.
- **Fuzzy rules**: worth trying on noisy or compressed sources, where hard decisions can shimmer between frames.
- **xBR style rules**: worth trying on anime and flat colour areas with long diagonal edges.

## How to compare

1. Pick a clip of a few seconds that includes faces, text, and fast motion.
2. Render the same clip with each rule at the same output size.
3. Check diagonal edges, small text, and frame to frame stability at 100 percent zoom.
4. Keep the rule that holds detail without adding ringing or flicker.

## Notes

Record the rule and settings next to the output file name. That makes later comparisons repeatable and helps when reporting visual issues.
