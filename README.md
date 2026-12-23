# veo-sparkle-remover

Removes the **visible** Gemini / Veo sparkle watermark from a video, including when it moves or zooms.
Everything runs on your own computer: no API key, no paid service, no uploads.

## One-prompt setup
Paste this into an AI agent that can run commands on your computer (Claude Code, Codex, or similar):

> Set up https://github.com/Udaydialani/veo-sparkle-remover and remove the sparkle watermark from my video at PATH

## Manual setup
Needs Python 3.9+ and [ffmpeg](https://ffmpeg.org/download.html) (`ffmpeg` and `ffprobe` on PATH).

    git clone https://github.com/Udaydialani/veo-sparkle-remover
    cd veo-sparkle-remover
    pip install -r requirements.txt
    python sparkle_remover.py "path/to/video.mp4"

The result is `video_clean.mp4` next to the input, plus a report listing frames to check by eye.
The original is not changed and the audio is copied as it is. The first run downloads the
[LaMa](https://github.com/advimman/lama) fill model (about 200 MB).

Options: `--cpu`, `--detect-only`, `--full-frame` (search the whole picture), `--best` (slower fill),
`--no-lama` (much faster, visibly worse), `--crf 18`, `-o out.mp4`.

## What to expect
- **Speed:** a 32-second 1080x1920 video took 26 minutes on CPU on an 8-thread PC. An NVIDIA GPU
  (install the CUDA build of PyTorch) should be faster.
- **Early version.** Tested on 1080x1920 videos from one project. Other sizes are scaled but not yet
  verified. Windows only so far.
- **Not perfect:** faint second or "ghost" sparkles can be missed, a sparkle sliding off the edge can leave a
  sliver, and fills over fine detail may smudge. Always watch the output.

## Scope and responsible use
- Only the visible sparkle is removed. **SynthID and other invisible AI markers are not touched**, and this
  project will not add that.
- Use it only on videos you have the right to edit, and check the terms of the service that made them.
- Label realistic AI-generated video where the law or the platform requires it.

Not affiliated with or endorsed by Google. MIT licence for this code; the LaMa model is a separate project
under its own licence.
