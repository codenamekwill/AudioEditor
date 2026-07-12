# Audio Forensics Toolkit — Working Desktop Build

A local, nondestructive audio inspection, comparison, and restoration app for macOS. It is a native desktop window, **not a localhost website**.

## Install
1. Unzip the folder.
2. Control-click `install.command` and choose **Open**.
3. Wait for **Installation complete**, then press Return.
4. Double-click `launch.command`.

The first install downloads the required Python packages. Later launches do not reinstall them.

If macOS blocks a command, Control-click it and choose Open, or use System Settings → Privacy & Security → Open Anyway.

## Included now
- Multi-file drag and drop
- Waveform, spectrogram, and average spectrum
- Flags for clipping, abrupt impulses/click candidates, DC offset, dropouts, hum, and sub-bass rumble
- Two-file time alignment, gain matching, correlation, null/difference waveform, spectral distance, duration/level/sample-rate comparison
- Nondestructive repair preview
- DC removal, de-click interpolation, 50/60 Hz hum notching, high-pass filtering, conservative spectral gating, peak normalization, edge fades
- Original/processed playback
- 24-bit WAV or FLAC export

## Important limitation
This does not honestly claim to identify “Suno” or prove AI generation. The anomaly display highlights measurable signal behavior. Building a valid generator-specific detector requires a labeled dataset and validation against unseen files.

## Troubleshooting
If launch fails, open `toolkit.log` in the folder. The launcher also displays the last error automatically.
