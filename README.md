# NEO HandNav Car

Drive the NEO Culture Tech Bluetooth car with hand gestures from a webcam. This is a car-only version of NEO HandNav: gestures the car does not need are disabled, and the app never controls the mouse or keyboard.

## Install

Requires Python 3.11 and a webcam.

Linux/macOS:

```bash
./setup.sh
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## Run

Without hardware, use the fake car (two terminals):

```bash
.venv/bin/python scripts/fake_car.py
./run_handnav.sh --port socket://127.0.0.1:7777
```

`./run_handnav.sh --dry-run` only prints the commands. For the real car, set `CAR_PORT` in `.env` and run `./run_handnav.sh` (Windows: `run_handnav.cmd`). See [docs/car-mode.md](docs/car-mode.md) for HC-08 setup and the firmware watchdog.

Commands go out as `F`, `B`, `L`, `R`, `S`, or as `Forward`, `Backward`, `Left`, `Right`, `Stop` with `CAR_COMMAND_FORMAT=word`. The Arduino code that receives them is in [firmware/NeoCar](firmware/NeoCar). For [firmware/TEST_RC](firmware/TEST_RC), which uses the phone app's letters, set `CAR_COMMAND_FORMAT=abcd`.

## Gestures

| Gesture | Action |
|---|---|
| Hold fist ~1 s, thumb tucked in | Arm / disarm the car |
| Closed hand, thumb up | Forward |
| Closed hand, thumb down | Reverse |
| Closed hand, thumb left / right | Turn left / right |
| Open palm | Stop |
| No hand | Stop; disarms after 3 s |
| Several hands in view | The nearest hand drives (drawn green), the others are ignored (grey) |

Keys: **Space** emergency stop and disarm, **Q** / **Esc** quit.

Disabled HandNav gestures: point (cursor), two fingers (scroll, pages, click), pinch/zoom. Fist no longer means play/pause, and thumbs no longer click. The enabled set is `CAR_GESTURES` in `car/car_controller.py`.

If the car reacts late, see "If the car reacts late" in [docs/car-mode.md](docs/car-mode.md).

## Project layout

```
main.py             Start here: the camera loop that connects everything
run_handnav.sh/.cmd Run the app        setup.sh  Install it
.env                Settings (port, timings)

vision/             What the camera sees: camera, hands, gestures, hand model
car/                What the car does: gesture -> command, Bluetooth link
ui/                 The window: status panel, drawn hands
firmware/NeoCar/    Arduino code that runs on the car
scripts/            Fake car for testing without hardware
tests/              Automated tests
docs/               Technical notes
```

Each file is described in [docs/car-mode.md](docs/car-mode.md).

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

## Technology

Python 3.11, OpenCV (running MediaPipe's hand models), bleak, pyserial, and python-dotenv.
