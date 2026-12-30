import json
import math
from pathlib import Path
from time import monotonic, sleep

from gpiozero import Motor, PWMOutputDevice, RotaryEncoder



WHEEL_RADIUS_CM = 5.8  # wheel radius [cm]
TRACK_WIDTH_CM = 31.1   # distance between the left and right wheels [cm] (turns only)

# Encoder pins (channel A, channel B). GPIO 17 is taken by right_pwm.
LEFT_ENCODER = (22, 27)
RIGHT_ENCODER = (23, 24)

STEPS_PER_REV = 11 * 56  # encoder steps per wheel turn (205 RPM motor, 1:56 gearbox)

TURN_SPEED = 1  # 0 to 1. Slower turns slip less and lose fewer encoder steps.

# Wheel matching: the wheel that is ahead is slowed by this fraction per step of lead.
# Raise it if the vehicle still drifts, lower it if it wobbles. 0 turns it off.
MATCH_GAIN = 0.01
MIN_FACTOR = 0.6  # never slow a wheel below this fraction of its normal speed

STALL_SECONDS = 0.5  # stop if either wheel doesn't move for this long


# ---------- lookup table: encoder steps -> cm, or degrees for turns ----------

# "Steps" is the average of the two wheels. When the vehicle turns in place, that average
# sets the angle: (left distance + right distance) / track width, in radians.
# Measured points are saved here by the "cal" command:
# {"forw": [[steps, amount], ...], "back": [...], "right": [...], "left": [...]}
TABLE_FILE = Path(__file__).with_name("steps_table.json")



def load_table():
    if TABLE_FILE.exists():
        return json.loads(TABLE_FILE.read_text())
    return {"forw": [], "back": [], "right": [], "left": []}


def amount_per_step(direction):
    """cm (or degrees) per encoder step from the wheel geometry, with no slipping."""
    if not WHEEL_RADIUS_CM:
        raise ValueError("set WHEEL_RADIUS_CM at the top of the file")
    cm = 2 * math.pi * WHEEL_RADIUS_CM / STEPS_PER_REV
    if direction in ("forw", "back"):
        return cm
    if not TRACK_WIDTH_CM:
        raise ValueError("set TRACK_WIDTH_CM at the top of the file")
    return math.degrees(cm / (TRACK_WIDTH_CM / 2))


def table_points(direction, table):
    """Sorted [(steps, mean amount)] starting at (0, 0). Repeated trials are averaged."""
    trials = {0: [0]}
    for steps, amount in table[direction]:
        trials.setdefault(steps, []).append(amount)
    return [(s, sum(a) / len(a)) for s, a in sorted(trials.items())]


def steps_for(direction, amount, table):
    """Encoder steps after which to cut the motors to move `amount` (cm or degrees)."""
    if amount < 0:
        raise ValueError("amount must not be negative")

    points = table_points(direction, table)
    for (s0, d0), (s1, d1) in zip(points, points[1:]):
        if d0 <= amount <= d1 and d1 > d0:
            return round(s0 + (amount - d0) * (s1 - s0) / (d1 - d0))

    # beyond the last measured point (or no points yet): use the wheel geometry
    last_steps, last_amount = points[-1]
    return round(last_steps + (amount - last_amount) / amount_per_step(direction))


class Vehicle:

    def __init__(self):
        self.left_motor = Motor(forward=26, backward=20)
        self.left_pwm = PWMOutputDevice(16)
        self.left_pwm.value = 0

        self.right_motor = Motor(forward=14, backward=15)
        self.right_pwm = PWMOutputDevice(17)
        self.right_pwm.value = 0

        self.left_encoder = RotaryEncoder(*LEFT_ENCODER, max_steps=0)
        self.right_encoder = RotaryEncoder(*RIGHT_ENCODER, max_steps=0)
        self.table = load_table()

    # ---------- continuous movement ----------

    def brake(self, seconds=0.15):
        """Short both motors so they stop at once instead of coasting."""

        for motor, pwm in ((self.left_motor, self.left_pwm),
                           (self.right_motor, self.right_pwm)):
            pwm.value = 1
            motor.forward_device.on()
            motor.backward_device.on()
        sleep(seconds)
        self.stop()

    def forward(self):
        self.left_pwm.value = 1
        self.left_motor.forward(speed=0.7)
        self.right_pwm.value = 1
        self.right_motor.forward(speed=0.7)

    def backward(self):
        self.right_pwm.value = 0.2
        self.right_motor.backward(speed=0.7)
        self.left_pwm.value = 0.2
        self.left_motor.backward(speed=0.7)

    def turn_right(self):
        self.left_motor.forward(speed=TURN_SPEED)
        self.left_pwm.value = 1
        self.right_motor.backward(speed=TURN_SPEED)
        self.right_pwm.value = 1

    def turn_left(self):
        self.left_motor.backward(speed=TURN_SPEED)
        self.left_pwm.value = 1
        self.right_motor.forward(speed=TURN_SPEED)
        self.right_pwm.value = 1

    def stop(self):
        self.left_motor.stop()
        self.right_motor.stop()

    # ---------- movement by distance / angle ----------

    def forward_distance(self, cm):
        self.move("forw", cm)

    def backward_distance(self, cm):
        self.move("back", cm)

    def turn_right_angle(self, degrees):
        self.move("right", degrees)

    def turn_left_angle(self, degrees):
        self.move("left", degrees)

    def move(self, direction, amount):
        return self._run_steps(direction, steps_for(direction, amount, self.table))

    def _run_steps(self, direction, target):
        """Run until the two wheels have moved `target` steps on average, then stop.

        On the way, the wheel that is ahead is slowed so that both move equally.
        Returns (left steps, right steps).
        """
        command = self.map_key_to_command(direction)
        if target <= 0:
            return 0, 0
        left_start = self.left_encoder.steps
        right_start = self.right_encoder.steps
        left = right = 0
        left_time = right_time = monotonic()
        try:
            command()
            left_speed = self.left_motor.value  # signed: negative = backward
            right_speed = self.right_motor.value
            while (left + right) / 2 < target:
                sleep(0.002)
                now = monotonic()
                # abs: the sign depends on the direction and on how A and B are wired
                new_left = abs(self.left_encoder.steps - left_start)
                new_right = abs(self.right_encoder.steps - right_start)
                if new_left != left:
                    left, left_time = new_left, now
                if new_right != right:
                    right, right_time = new_right, now

                for name, last_time in (("left", left_time), ("right", right_time)):
                    if now - last_time > STALL_SECONDS:
                        raise RuntimeError(
                            f"{name} encoder stuck (left {left}, right {right}, target "
                            f"{target} steps): check its wiring and that the wheel turns")

                lead = left - right  # positive: the left wheel is ahead
                slow = max(MIN_FACTOR, 1 - MATCH_GAIN * abs(lead))
                self.left_motor.value = left_speed * (slow if lead > 0 else 1)
                self.right_motor.value = right_speed * (slow if lead < 0 else 1)
        finally:
            self.brake()  # also stops the motors on an error or Ctrl+C
        return left, right

    # ---------- building the lookup table ----------

    def calibrate(self, direction, steps):
        """Run `steps` steps, then save the distance or angle that you measured."""
        left, right = self._run_steps(direction, steps)
        print(f"left {left}, right {right} steps")
        sleep(0.5)  # let the vehicle roll to a stop
        unit = "cm" if direction in ("forw", "back") else "degrees"
        answer = input(f"measured {unit} (Enter = skip this trial): ").strip()
        if answer:
            self.table[direction].append([steps, float(answer)])
            TABLE_FILE.write_text(json.dumps(self.table, indent=1))
            print(direction, "table:", table_points(direction, self.table))

    # ---------- keyboard control ----------

    def map_key_to_command(self, key):
        mapa = {
            "forw": self.forward,
            "back": self.backward,
            "right": self.turn_right,
            "left": self.turn_left,
        }
        return mapa[key]

    def control(self, words):
        """forw 20 = move 20 cm, right 90 = turn 90 degrees, cal forw 600 = calibrate."""
        #words = input("enter direction, cm or degrees (or: cal direction steps): ").split()
        words = words.split()
        if len(words) == 3 and words[0] == "cal":
            self.calibrate(words[1], int(words[2]))
        else:
            direction, amount = words
            print("target:", steps_for(direction, float(amount), self.table), "steps")
            left, right = self.move(direction, float(amount))
            print(f"left {left}, right {right} steps")


    def move(self, dist_in_cm):
        if(dist_in_cm >= 0):
            self.control("forw " + str(dist_in_cm))
        else:
            self.control("back " + str(dist_in_cm))

    def turn_cw(self, degrees):
        if(degrees >= 0):
            self.control("right " + str(degrees))
        else: 
            self.control("left " + str(degrees))




if __name__ == "__main__":
    rpi_vehicle = Vehicle()
    while True:
        try:
            words = input("enter direction, cm or degrees (or: cal direction steps): ")
        except (ValueError, KeyError, RuntimeError) as error:
            print("error:", error)