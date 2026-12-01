# Rock Paper Scissors — Ghost Tower

A webcam-based Rock Paper Scissors game built with Python, OpenCV, and
MediaPipe. Play with hand gestures, challenge a move-history Ghost, or climb
the ten-floor Tower campaign.

## Author

**Adem Amin Armani**

Created for learning and fun.

## Features

- Real-time hand tracking and Rock, Paper, Scissors gesture recognition
- Animated neon-style round results
- Normal mode with a random CPU opponent
- Optional Ghost opponent that predicts moves from your play history
- Ten-floor Tower campaign with progressively harder opponents
- Best-of-three matches and sequential floor unlocks
- Synthesized countdown, result, and impact sounds on Windows
- Local webcam processing; the game does not record or upload camera frames

## Screenshots

These previews show the game's rendered screens with a generated background;
they are not webcam recordings. The Tower lobby preview uses sample unlock
progress.

### Normal mode

![Normal mode preview](screenshots/normal-mode.png)

### Ghost opponent

![Ghost mode preview](screenshots/ghost-mode.png)

### Tower campaign

![Tower lobby preview](screenshots/tower-lobby.png)

### Tower arena

![Tower arena preview](screenshots/tower-arena.png)

## Requirements

- Windows 10 or Windows 11
- Python 3.12
- A webcam with camera permissions enabled

## Installation

Open PowerShell in the project folder and create a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run

```powershell
python rps.py
```

## Modes

### Normal mode

Normal mode is the default. Show your hand to start a round, or press `SPACE`.
Press `G` to switch between the random CPU and the learning Ghost. The Ghost
uses your valid moves from both Normal and Tower games, even while you are
playing against the regular CPU.

### Tower campaign

Press `T` to open the Tower, use `UP`/`DOWN` (or `W`/`S`) to choose an unlocked
floor, and press `ENTER` or `SPACE` to enter the arena. Win two rounds to clear
a floor and unlock the next one. Draws do not count toward either player's
match score. Press `T` to return to Normal mode.

## Controls

| Key | Action |
|---|---|
| Show your hand | Start a round |
| `SPACE` | Start a round or enter a selected Tower floor |
| `G` | Toggle Ghost opponent in Normal mode |
| `T` | Switch between Normal mode and the Tower |
| `UP` / `DOWN`, `W` / `S` | Select a Tower floor |
| `ENTER` | Enter the selected Tower floor |
| `ESC` | Return to the Tower lobby during a match |
| `M` | Toggle sound |
| `R` | Reset scores and round log |
| `Q` or window `X` | Quit |

## Ghost learning and saved progress

The Ghost predicts moves from your valid move history. Its memory is shared
between Normal and Tower mode and survives `R` resets and mode switches.
Learning history and unlocked Tower floors are kept in memory only; they reset
when the application closes.

## Troubleshooting

### The webcam does not open

- Close other applications that may be using the camera.
- Check Windows camera privacy settings and allow desktop apps to access it.
- Confirm that the webcam is connected and available.

### No sound

- Check the Windows output device and volume.
- Confirm the HUD says `M SOUND ON`; press `M` to toggle sound.

### Dependencies fail to install

- Confirm that Python 3.12 is selected.
- Upgrade pip, then retry:

```powershell
python -m pip install --upgrade pip
pip install --force-reinstall -r requirements.txt
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
