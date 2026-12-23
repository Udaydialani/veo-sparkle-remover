---
name: veo-sparkle-remover
description: Remove the visible Gemini/Veo sparkle watermark from a video, locally. Use when the user asks to remove the sparkle watermark from their own AI-generated video.
---

Run from the folder that holds this file.

1. Check `python --version` (3.9+), `ffmpeg -version` and `ffprobe -version`. If something is missing, tell the
   user what you will install and ask first (ffmpeg: `winget install Gyan.FFmpeg`, `brew install ffmpeg`, or
   `sudo apt install ffmpeg`).
2. `pip install -r requirements.txt` (a virtual environment is fine). With an NVIDIA GPU, install the CUDA build
   of torch using the command from pytorch.org.
3. `python sparkle_remover.py "<input video>"`. Tell the user it can take a long time on CPU (about 26 minutes
   for 32 s of 1080x1920), and run it in the background.
4. Check the output: extract crops of the bottom-right area from several frames in every shot and compare with
   the input. Look at every frame range in the report's `still_visible_frames` and `possible_missed_frames`.
5. Tell the user the output path and anything still visible. Do not claim it is clean without looking.

Never overwrite the original. Never try to remove or weaken SynthID or any invisible AI marker. Remind the
user that realistic AI video may still need an AI label.
