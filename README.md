# Hand Gesture Recognition

Real-time hand gesture recognition system using OpenCV + MediaPipe + NumPy.

## Project Structure

```text
hand-gesture-recognition/
├─ assets/
├─ config/
│  └─ settings.py
├─ src/
│  ├─ main.py
│  ├─ camera/video_capture.py
│  ├─ detection/hand_detector.py
│  ├─ gestures/classifier.py
│  ├─ actions/executor.py
│  └─ utils/drawing.py
├─ tests/
├─ requirements.txt
└─ .gitignore
```

## Run Step by Step (Windows PowerShell)

1. Create and activate virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run application:

```powershell
python -m src.main
```

4. Show your hand to the camera:
- `PINCH` -> Select
- `OPEN_PALM` -> Navigate
- `FIST` -> Pause

5. Press `q` to close.

## Troubleshooting

- If camera does not open, change `CAMERA_INDEX` in `config/settings.py` (`0`, `1`, `2`).
- If webcam permission is blocked, allow camera access in Windows privacy settings.
