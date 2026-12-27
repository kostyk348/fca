# FAQ and troubleshooting

This guide collects common questions about fca, the fuzzy cellular rule 2x upscaler for older video and anime. It complements the README and the notes in the docs folder.

## FAQ

### Which input works best?

Clean, low resolution line art and older animation usually benefit most. Already sharp or heavily compressed sources may show little gain, so compare a short clip before processing a full file.

### Which rule should I try first?

Start with the default settings, then compare the scale2x, fuzzy and xbr options on the same frame. The best choice depends on line thickness, noise and how much detail the source still contains.

### Can I use fca with mpv?

Yes. The repository includes GLSL shaders for mpv. Follow the shader instructions in the README and confirm that your mpv build supports user shaders.

### Does fca change the frame rate or audio?

No. It upscales image frames. Frame rate, audio and subtitles are handled by the player or encoding pipeline around it.

## Troubleshooting

### The output looks too sharp or creates halos

Try a different rule, reduce any sharpening applied later in the pipeline, and test on a frame with thin lines and flat colour. Check that the source is not being upscaled twice.

### Performance is lower than expected

Confirm that the release build is in use, check whether AVX2 is available on the processor, and test with the temporal tile cache settings described in the README. Close other GPU heavy applications when testing mpv shaders.

### The shader does not load in mpv

Check the shader path, look for errors in the mpv console, and confirm the file has not been renamed. Try one shader at a time so a second shader does not hide the result of the first.

### Colours look washed out

Compare the same frame with fca disabled. If only the upscaled output differs, check colour space and range settings in the player or encoder before changing fca settings.

## Reporting a problem

Open an issue with the fca version or commit, operating system, processor, player or encoder used, the rule selected, and a small sample frame if you can share one. Include the exact command or shader configuration and describe what you expected to see.
