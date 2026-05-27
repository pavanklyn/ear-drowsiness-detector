# Eye Aspect Ratio (EAR) Drowsiness Detection System

A real-time driver drowsiness detector using facial landmark analysis.
Triggers an automatic alarm when eyes remain closed beyond a threshold duration.

---

## How It Works

The Eye Aspect Ratio (EAR) measures eye openness using 6 facial landmark points:

```
EAR = (|p2−p6| + |p3−p5|) / (2 × |p1−p4|)
```

- EAR ≈ 0.30 → Eyes open
- EAR ≈ 0.25 → Threshold (configurable)
- EAR ≈ 0.08 → Eyes closed

If EAR stays below the threshold for ~2 seconds (48 frames), the alarm triggers.

---

## Project Structure

```
ear_drowsiness_detector/
├── drowsiness_detector.py      # Main detection script
├── calibrate.py                # Personal EAR threshold calibration
├── ear_utils.py                # EAR calculation utilities
├── requirements.txt            # Python dependencies
├── sounds/
│   └── alarm.wav               # (Add your own alarm sound here)
└── shape_predictor_68_face_landmarks.dat   # (Download separately)
```

---

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Note for dlib on Windows:** Install CMake and Visual Studio Build Tools first, or use a pre-built wheel:
> ```
> pip install cmake
> pip install dlib
> ```

### 2. Download the facial landmark model

Download from the official dlib model repository:

```
http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
```

Extract and place `shape_predictor_68_face_landmarks.dat` in the project root folder.

### 3. Add an alarm sound (optional)

Place a `.wav` file at `sounds/alarm.wav`. Any short beeping sound works.
Free alarm sounds: https://freesound.org

---

## Usage

### Run the detector

```bash
python drowsiness_detector.py
```

### With custom options

```bash
# Custom threshold
python drowsiness_detector.py -t 0.22

# Custom alarm duration (frames at ~24fps; 48 = ~2 sec)
python drowsiness_detector.py -f 60

# Specify camera index (0 = default webcam, 1 = external)
python drowsiness_detector.py -c 1

# Custom alarm sound
python drowsiness_detector.py -s path/to/alarm.wav

# All options
python drowsiness_detector.py -t 0.22 -f 48 -c 0 -s sounds/alarm.wav
```

### Keyboard controls

| Key | Action              |
|-----|---------------------|
| `q` | Quit the program    |
| `r` | Reset / stop alarm  |

---

## Calibration (Recommended)

Run the calibration script to find your personal EAR threshold:

```bash
python calibrate.py
```

Follow the on-screen instructions:
1. Keep eyes **open** for 5 seconds
2. Keep eyes **closed** for 3 seconds

Your recommended threshold is saved to `config.json` and printed at the end.

---

## Command-Line Arguments Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `-p` / `--predictor` | `shape_predictor_68_face_landmarks.dat` | Path to landmark model |
| `-t` / `--threshold` | `0.25` | EAR threshold |
| `-f` / `--frames` | `48` | Consecutive closed frames before alarm |
| `-s` / `--sound` | `sounds/alarm.wav` | Alarm sound file path |
| `-c` / `--camera` | `0` | Camera index |

---

## Applications

- Smart Cars / ADAS
- Driver Safety Systems
- Fleet Management
- Transport Industry Monitoring

---

## Troubleshooting

**`dlib` fails to install:**
- Windows: Install [CMake](https://cmake.org/) and Visual Studio C++ Build Tools
- Or use Anaconda: `conda install -c conda-forge dlib`

**No face detected:**
- Ensure good lighting on your face
- Face the camera directly
- Try increasing camera resolution

**Alarm fires too easily / not enough:**
- Run `calibrate.py` to set a personal threshold
- Increase `-f` frames value to require longer closed duration

**Camera not found:**
- Try `-c 1` or `-c 2` for external cameras
