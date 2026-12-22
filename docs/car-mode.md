# NEO HandNav Car: technical notes

The app drives the club's Bluetooth car with hand gestures. It uses the
HandNav hand tracker and gesture classifier and sends the same one-letter
commands as the phone RC app: `F` forward, `B` backward, `L` left, `R` right,
`S` stop.

```
Camera -> HandTracker -> GestureClassifier -> CarController -> CommandSender -> BleLink -> HC-08 -> Arduino
          (reused)       (reused)            gesture->F/B/L/R/S  ~20 per second   bleak
```

| File | Role |
|---|---|
| `main.py` | Camera loop |
| `vision/camera.py` | Background reader that always returns the newest frame |
| `vision/hand_tracker.py` | Finds all palms, then the 21 landmarks of the driving hand and the runner-up |
| `vision/hand_selector.py` | Picks the nearest hand when several are in view |
| `vision/gesture_classifier.py` | Hand landmarks -> gesture; only `CAR_GESTURES` are enabled |
| `car/car_controller.py` | Enabled gestures, gesture -> command, arm/disarm, safety rules |
| `car/ble_link.py` | Bluetooth link to the HC-08 with background reconnect |
| `car/car_link.py` | The same over USB or to the fake car, 20 Hz keep-alive |
| `ui/car_overlay.py` | Car status panel: link, ARMED/DISARMED, current command |
| `firmware/NeoCar/` | Arduino sketch for the car: Bluetooth data -> action |
| `scripts/fake_car.py` | Fake car for testing without hardware |
| `tests/` | Automated tests |

## Gestures

| Gesture | Command |
|---|---|
| Hold fist ~1 s, thumb tucked in | Arm / disarm (toggles once; release before toggling again) |
| Closed hand, thumb up | `F` forward |
| Closed hand, thumb down | `B` backward |
| Closed hand, thumb to your left / right | `L` / `R` turn |
| Open palm, any other pose | `S` stop |
| No hand | `S` stop; disarms after 3 s |
| Several hands in view | The nearest hand drives; the others are ignored |
| Space key | Emergency stop and disarm |

Each thumb direction covers about 41 degrees to either side; on a diagonal
neither direction is accepted. To stop, open the palm: tucking the thumb in also
stops the car, but holding that fist for a second disarms it. An open palm, a fist or losing the hand stops the car as soon as it is
recognized; an unknown pose stops it after `CAR_UNKNOWN_GRACE_MS` (150 ms).
Moving or changing direction needs the pose
to be held for `CAR_COMMAND_CONFIRM_MS` (60 ms) first.

## Several hands in view

The hand with the biggest palm in the picture, which is the one nearest the
camera, drives the car and is drawn green; the others are drawn grey and ignored.
The panel shows for example `(nearest of 3)`. Control stays with the same hand until another
hand is clearly nearer (palm 12% bigger), so two hands at a similar distance do
not take turns. Anyone whose hand gets nearer to the camera than the driver's
takes over the car.

When the driver's hand disappears, the car stops. A hand at a similar distance can
take over at once; a clearly farther one has to wait half a second, so a
bystander does not drive when the driver is missed for a few frames.

The hand most likely to take over is followed with all its fingers too, so its
gesture is already known when it gets nearer than the driver's. If that gesture
means another direction, the car still stops for `CAR_COMMAND_CONFIRM_MS` first.

There is no limit on the number of hands, and more than two do not slow tracking
down: the rest are only searched for palms, so they are drawn without fingers.

## Disabled gestures

Two fingers (scroll, pages, click), point and pinch/zoom come from HandNav and are
not used here. The classifier reports them as `NONE` (shown as "Unknown"), so
they can neither move nor arm the car. The enabled set is `CAR_GESTURES` in
`car/car_controller.py`; to use another gesture, map it to a command in
`GESTURE_TO_COMMAND`, which also enables it.

## Testing without the car

1. Start the fake car. It behaves like `firmware/NeoCar`: it accepts both
   formats, replies with its action and stops after 300 ms without a command.

   ```bash
   python scripts/fake_car.py              # window with a top-view car
   python scripts/fake_car.py --no-gui     # terminal log only
   python scripts/fake_car.py --no-watchdog  # behave like the original firmware
   ```

2. In another terminal, start the app pointed at the fake car:

   ```bash
   python main.py --port socket://127.0.0.1:7777
   ```

3. Hold a fist until `ARMED`, then stick the thumb up: the fake car drives forward and its
   terminal prints `S -> F (FORWARD)`. Press Ctrl+Z in the
   app's terminal while the car is moving to freeze it: the fake car reports
   `WATCHDOG ... -> STOP` (`fg` resumes). Quitting normally sends `S` first.

`python main.py --dry-run` prints the commands without any car.

In VS Code, run the compound launch configuration
**"Car: Xe ảo + điều khiển cử chỉ (chạy cả hai)"** to start both.

Automated tests (no camera needed):

```bash
python -m unittest discover -s tests
```

## If the car reacts late

The panel shows `FPS`. Expect about 30.

* **Well under 30 FPS:** the webcam is probably slowing down in dim
  light. Add light, or on Linux turn that behaviour off until the next reboot:
  `v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0` (the picture gets
  darker). Hand tracking runs on the CPU, so also close other heavy programs and
  plug the laptop in.
* **Too sensitive:** raise `CAR_COMMAND_CONFIRM_MS`; each extra 33 ms is one more
  camera frame of delay.

## Connecting the real car (HC-08)

The HC-08 uses Bluetooth Low Energy: no pairing, no PIN and no serial port on the
laptop. Turn on the laptop's Bluetooth and set this in `.env`:

```
CAR_PORT=ble://HC-08
```

`HC-08` is the module's factory name. If several cars are nearby, use the address
of yours, e.g. `CAR_PORT=ble://AA:BB:CC:DD:EE:FF`; the panel shows it once
connected (macOS shows its own ID instead, which works too).

| HC-08 | Arduino Uno/Nano |
|---|---|
| VCC | 5V on a breakout board that accepts it; 3.3V for the bare module |
| GND | GND |
| TXD | Pin 0 (RX) |
| RXD | Pin 1 (TX) through a voltage divider: the module takes 3.3 V signals |

The module's LED blinks while waiting and stays on when connected. If the panel
says `not found`, check its power and close any phone app that is connected to it:
it accepts one connection and is invisible meanwhile.

`Serial.begin(...)` in the firmware must match the HC-08 (9600 from the factory).
If the link drops, the panel shows `DISCONNECTED` and the app keeps reconnecting;
the car must stop by itself (firmware watchdog).

Over a USB cable, with the HC-08 unplugged, use `CAR_PORT=/dev/ttyACM0` or
`/dev/ttyUSB0` (Windows: `COM5`) and set `CAR_BAUDRATE` to the firmware's speed.
On Linux your user needs access to the port (`uucp` group on Arch, `dialout` on
Debian/Ubuntu).

## Bluetooth data

| Gesture | `CAR_COMMAND_FORMAT=letter` | `CAR_COMMAND_FORMAT=word` | Action on the car |
|---|---|---|---|
| Thumb up | `F` | `Forward` + newline | `ACTION_FORWARD` |
| Thumb down | `B` | `Backward` + newline | `ACTION_BACKWARD` |
| Thumb left | `L` | `Left` + newline | `ACTION_LEFT` |
| Thumb right | `R` | `Right` + newline | `ACTION_RIGHT` |
| Everything else | `S` | `Stop` + newline | `ACTION_STOP` |

Plain ASCII, repeated up to 20 times per second. `letter` is the default and
matches `firmware/NeoCar` and the fake car.

`CAR_COMMAND_FORMAT=abcd` is for `firmware/TEST_RC`, which uses the arrow buttons
of the phone app: `A` forward, `C` backward, `D` left, `B` right, `S` stop. The
setting must match the sketch on the car: `B` means backward in one and right in
the other. The fake car does not understand `abcd`.

## Car firmware

`firmware/NeoCar/` is a ready Arduino sketch, except for the motor code:

1. Open `NeoCar.ino` and paste the car's motor code into the six functions at
   the top (`setupMotors`, `moveForward`, ...).
2. Disconnect the HC-08 from pins 0/1, upload, connect it again.

`readAction(char)` in `CarAction.h` turns received data into an action and works
for both formats without changes. To add it to an existing sketch, copy that file
next to it and call `readAction((char)Serial.read())`.

When the action changes, the car sends its name back and the laptop panel shows
it as `Car: Forward`. That confirms the data went all the way to the car and was
understood. After 300 ms without a command the sketch stops the motors.

Older firmware without these parts also works, but shows no `Car:` reply and,
without the timeout, keeps running the last command if the laptop or Bluetooth
link fails. Check that it ignores unknown characters before using `word`.
