# Contributing

## Development setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Before submitting a change

1. Keep changes focused and update the README when controls or behavior change.
2. Check syntax with `python -m py_compile rps.py`.
3. Run the game with a webcam and test the affected mode and controls.
4. Do not include virtual environments, generated files, or camera recordings.

## Pull request checklist

- The game starts without an unexpected error.
- Gesture detection and the relevant game mode work as described.
- Tower floors unlock only after winning the match.
- Ghost history is preserved when resetting scores.
- Dependencies and documentation match the code.
