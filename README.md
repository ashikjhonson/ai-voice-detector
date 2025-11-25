# Deepfake Voice Detector

Lightweight CLI tool for flagging AI-generated speech using classic signal-processing features. It analyses any `.wav`/`.mp3` clip, surfaces the most suspicious acoustic traits, and outputs a simple verdict plus confidence score.

## Features
- **Pure Python** signal analysis (no heavyweight pretrained checkpoints)
- **Ensemble detector** that blends calibrated heuristics with spectral/temporal consistency checks
- **Rich feature set**: harmonic-to-noise ratio (HNR), pitch/jitter/shimmer, MFCC variation, formant stability, entropy statistics, etc.

## Requirements
Install the core dependencies:

```bash
pip install -r requirements.txt
```

`librosa` pulls in `soundfile`/`audioread` automatically, so no extra packages are needed for common audio formats.

## Usage

```bash
python main.py <audio_file>
```

Output is intentionally minimal for easy scripting:

```
AI-Generated
0.952
```

## How It Works
1. `main.py` handles CLI parsing, validation, and displays the final verdict.
2. `detector.py` contains the complete pipeline:
   - `AudioProcessor`: loads, trims silence, normalises, resamples.
   - `FeatureExtractor`: computes spectral, prosodic, quality, and advanced descriptors with `librosa`.
   - `DeepfakeVoiceDetector`: scores indicators that empirically separate human vs. AI speech (e.g., AI voices often combine low HNR + low entropy + high jitter/shimmer because they overcompensate for naturalness).

The calibrated heuristics intentionally prefer high-confidence human calls over false AI alarms; switch to `ensemble` for stricter checks.

## Project Structure
```
.
├── main.py          # CLI entry point
├── detector.py      # Detector, feature extraction, heuristics
├── config.yaml      # Future expansion / tuning knobs
├── requirements.txt # Python dependencies
└── audio samples    # test.mp3, audio.mp3, etc.
```

## Extending
- Plug in a classifier trained on extracted features (see `FeatureExtractor` outputs).
- Replace the heuristic layer with a lightweight ML model (e.g., XGBoost).
- Feed multi-channel audio, longer clips, or streaming input by adapting `AudioProcessor`.

PRs welcome!

