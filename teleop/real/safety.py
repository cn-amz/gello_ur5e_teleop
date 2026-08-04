"""SafetyFilter — the only sanctioned path from a GELLO reading to a servoJ target.

Why this exists
---------------
The simulation path needs no filtering: a MuJoCo position actuator saturates
on its own, so a wild target just means a fast move. On real hardware a large
single-frame step handed to servoJ is how you get a protective stop, or a
collision. GELLO makes this concrete — it is backdriven and unpowered, so it
collapses when released, and a dropped Dynamixel packet reads as a step change.

Every target sent to the real robot passes through filter(). Nothing else may
call servoJ. See .agents/gello-teleop.md for that rule.

Enforcement order (each stage feeds the next):

    1. validity      NaN / None / wrong shape          → hold previous target
    2. jump reject   input step > MAX_FRAME_JUMP       → hold previous target
    2b. tracking lag input ahead by > MAX_TRACKING_LAG → request disengage
    3. staleness     invalid for > STALE_INPUT_TIMEOUT → request disengage
    4. velocity      clamp to MAX_JOINT_VELOCITY
    5. acceleration  clamp to MAX_JOINT_ACCELERATION
    6. joint limits  clip to software limits
    7. TCP floor     forward-kinematics preview; veto if below the table

Stages 1-3 are input sanitation and 4-7 are output shaping, which is why a
rejected input still produces a valid (held) target rather than no target.

Two reference points, deliberately kept apart:

    prev_input   the last accepted GELLO reading. Stage 2 measures against
                 this, so it detects a discontinuity in the *input*.
    prev_target  the last value sent to the robot. Stages 4-6 measure against
                 this, so they bound the *robot's* motion.

Conflating them is a real bug: rate limiting makes prev_target lag prev_input
whenever the operator outpaces the velocity cap, and a stage-2 check against
prev_target then reads ordinary brisk motion as a corrupt packet. Stage 2b
covers what that conflation used to catch by accident — a lag so large the
robot could never catch up — but disengages cleanly instead of stalling.
"""

import time

import numpy as np

try:
    from . import config
except ImportError:  # run directly as a script
    import config


class FilterResult:
    """Outcome of one filter() call.

    `accepted` and `clamped` answer different questions and are deliberately
    independent:

        accepted=True   the raw input was trustworthy (stages 1-3 passed)
        clamped=[...]   the output was shaped to stay safe (stages 4-7)

    Normal teleop is accepted=True with clamped=['velocity'] — the rate
    limiter holds a small steady following lag, which is expected, not a
    fault. accepted=False is the signal something is wrong with the input.

    Attributes:
        target:     the joint target to send, or None if nothing should be sent
        accepted:   True if the raw input passed sanitation (stages 1-3)
        clamped:    names of the stages that shaped the target (stages 4-7)
        reason:     human-readable explanation when not accepted
        disengage:  True if the caller must leave TELEOP and stop the robot
    """

    __slots__ = ("target", "accepted", "clamped", "reason", "disengage",
                 "allow_gripper_close")

    def __init__(self, target=None, accepted=True, clamped=None,
                 reason="", disengage=False, allow_gripper_close=False):
        self.target = target
        self.accepted = accepted
        self.clamped = clamped or []
        self.reason = reason
        self.disengage = disengage
        self.allow_gripper_close = allow_gripper_close

    def __repr__(self):
        if self.disengage:
            tag = "DISENGAGE"
        elif not self.accepted:
            tag = "rejected"
        else:
            tag = "ok"
        return (f"<FilterResult {tag} clamped={self.clamped} "
                f"reason={self.reason!r}>")


class SafetyFilter:
    """Stateful per-joint safety filter for real-hardware joint targets.

    State carried between frames: the last accepted target and the velocity
    implied by it. Both are needed because velocity clamping is relative to
    the previous target and acceleration clamping is relative to the
    previous velocity.

    Args:
        fk_check: optional callable(q) -> float returning the TCP height in
            the robot base frame for joint configuration q. When supplied,
            targets whose predicted TCP is below MIN_TCP_HEIGHT are vetoed.
            Pass None to skip stage 7 (used by the unit selftest).
    """

    def __init__(self, fk_check=None,
                 max_velocity=config.MAX_JOINT_VELOCITY,
                 max_acceleration=config.MAX_JOINT_ACCELERATION,
                 limits_lower=config.JOINT_LIMITS_LOWER,
                 limits_upper=config.JOINT_LIMITS_UPPER,
                 max_frame_jump=config.MAX_FRAME_JUMP,
                 max_input_velocity=config.MAX_INPUT_VELOCITY,
                 max_tracking_lag=config.MAX_TRACKING_LAG,
                 stale_timeout=config.STALE_INPUT_TIMEOUT,
                 min_tcp_height=config.MIN_TCP_HEIGHT):
        self.fk_check = fk_check
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.limits_lower = np.asarray(limits_lower, dtype=np.float64)
        self.limits_upper = np.asarray(limits_upper, dtype=np.float64)
        self.max_frame_jump = max_frame_jump
        self.max_input_velocity = max_input_velocity
        self.max_tracking_lag = max_tracking_lag
        self.stale_timeout = stale_timeout
        self.min_tcp_height = min_tcp_height

        self.prev_target = None      # last value sent to the robot
        self.prev_input = None       # last accepted raw reading
        self.prev_velocity = np.zeros(6)
        self.last_valid_time = None

        # Diagnostics — surfaced by the teleop status line, not control logic
        self.stats = {
            "frames": 0, "invalid": 0, "jump_rejected": 0,
            "velocity_clamped": 0, "acceleration_clamped": 0,
            "limit_clipped": 0, "floor_vetoed": 0, "disengaged": 0,
        }

    # ── Lifecycle ────────────────────────────────────────────────

    def reset(self, current_q):
        """Seed the filter from the robot's measured position.

        Must be called at engagement, before the first filter() call, so the
        first frame is clamped relative to where the robot actually is rather
        than to a stale target from a previous session.
        """
        self.prev_target = np.asarray(current_q, dtype=np.float64).copy()
        # prev_input starts unset rather than at current_q: the first raw
        # reading has nothing to be a discontinuity from, and seeding it with
        # the robot pose would make an already-aligned-but-not-identical
        # leader position look like a jump.
        self.prev_input = None
        self.prev_velocity = np.zeros(6)
        self.last_valid_time = time.time()

    # ── Main entry point ─────────────────────────────────────────

    def filter(self, raw_target, dt=config.CONTROL_DT, now=None):
        """Sanitize one raw joint target.

        Args:
            raw_target: desired joint positions (rad), or None
            dt: seconds since the previous filter() call
            now: timestamp override (for deterministic tests)

        Returns:
            FilterResult
        """
        if now is None:
            now = time.time()
        if self.prev_target is None:
            raise RuntimeError("SafetyFilter.reset() must be called before filter()")

        self.stats["frames"] += 1
        clamped = []

        # ── 1. Validity ──────────────────────────────────────────
        valid = raw_target is not None
        if valid:
            candidate = np.asarray(raw_target, dtype=np.float64)
            valid = candidate.shape == (6,) and bool(np.all(np.isfinite(candidate)))

        if not valid:
            self.stats["invalid"] += 1
            return self._hold(now, "invalid input (None/NaN/shape)")

        # ── 2. Single-frame jump rejection ───────────────────────
        # Measured against the previous *raw input*, not the previous target.
        # This distinction matters: the rate limiter deliberately makes the
        # target lag the input whenever the operator moves faster than
        # MAX_JOINT_VELOCITY, so comparing against the target would read
        # normal following lag as a corrupt packet, hold, and then disengage
        # on staleness — punishing the operator for moving briskly.
        #
        # The budget scales with elapsed time so a slow frame is not itself
        # a jump; a corrupt Dynamixel packet is a discontinuity at any dt.
        if self.prev_input is not None:
            budget = max(self.max_frame_jump,
                         self.max_input_velocity * max(dt, 0.0))
            step = np.abs(candidate - self.prev_input)
            if np.any(step > budget):
                self.stats["jump_rejected"] += 1
                worst = int(np.argmax(step))
                # prev_input is intentionally NOT updated here: a single
                # corrupt packet must not become the new reference, or the
                # next (good) frame looks like a jump back.
                return self._hold(
                    now,
                    f"input jump J{worst}={np.degrees(step[worst]):.1f}° "
                    f"> {np.degrees(budget):.0f}°")

        # ── 2b. Tracking-lag guard ───────────────────────────────
        # Rate limiting is only safe while the robot can still catch up. If
        # the operator has run far ahead, the robot is holding a large stored
        # displacement it will sweep through as soon as it can — the exact
        # surprise motion this filter exists to prevent. Disengage instead.
        lag = np.abs(candidate - self.prev_target)
        if np.any(lag > self.max_tracking_lag):
            worst = int(np.argmax(lag))
            self.stats["disengaged"] += 1
            # Distinguish the two causes, because the operator's remedy
            # differs: slow down, versus you have driven GELLO past a
            # joint limit the robot will never reach.
            at_limit = (self.prev_target[worst] >= self.limits_upper[worst] - 1e-6
                        or self.prev_target[worst] <= self.limits_lower[worst] + 1e-6)
            if at_limit:
                advice = (f"J{worst} is at its software limit "
                          f"({np.degrees(self.prev_target[worst]):+.1f}°) — "
                          f"GELLO has been driven past the robot's reach")
            else:
                advice = "the robot cannot keep up; move GELLO more slowly"
            return FilterResult(
                target=None, accepted=False, disengage=True,
                reason=f"tracking lag J{worst}="
                       f"{np.degrees(lag[worst]):.1f}° > "
                       f"{np.degrees(self.max_tracking_lag):.0f}° — {advice}")

        # Input accepted — this is the only place the staleness clock resets.
        self.last_valid_time = now
        self.prev_input = candidate.copy()

        # ── 4. Velocity clamp ────────────────────────────────────
        # The requested velocity is the position error over one frame. On
        # its own that is a P controller with gain 1/dt (= 100 at 100 Hz),
        # so it is capped twice: by the flat velocity limit, and by the
        # speed from which the acceleration limit can still bring the joint
        # to rest before it reaches the target (v <= sqrt(2*a*|error|)).
        #
        # The braking cap is what makes this settle. Without it the
        # acceleration stage overshoots, has to decelerate at a bounded
        # rate, overshoots the other way, and limit-cycles forever instead
        # of tracking.
        error = candidate - self.prev_target
        v_request = error / dt if dt > 0 else np.zeros(6)

        v_brake = np.sqrt(2.0 * self.max_acceleration * np.abs(error))
        v_cap = np.minimum(self.max_velocity, v_brake)

        velocity = np.clip(v_request, -v_cap, v_cap)
        if np.any(np.abs(v_request) > v_cap + 1e-12):
            clamped.append("velocity")
            self.stats["velocity_clamped"] += 1

        # ── 5. Acceleration clamp ────────────────────────────────
        max_dv = self.max_acceleration * dt
        dv = velocity - self.prev_velocity
        if np.any(np.abs(dv) > max_dv + 1e-12):
            velocity = self.prev_velocity + np.clip(dv, -max_dv, max_dv)
            clamped.append("acceleration")
            self.stats["acceleration_clamped"] += 1

        target = self.prev_target + velocity * dt

        # ── 6. Software joint limits ─────────────────────────────
        # Assign unconditionally. An earlier revision only took the clipped
        # value when `not np.allclose(clipped, target)`, but allclose's default
        # rtol=1e-5 is *relative*: near the ±170° limit (2.967 rad) it tolerates
        # a ~3e-5 rad breach, so the clip was skipped exactly where it matters
        # most and the target sat marginally outside the limit. The comparison
        # now only decides whether to report, never whether to enforce.
        clipped = np.clip(target, self.limits_lower, self.limits_upper)
        if np.any(clipped != target):
            clamped.append("joint_limit")
            self.stats["limit_clipped"] += 1
        target = clipped

        # ── 7. TCP floor veto ────────────────────────────────────
        # Preview the target through forward kinematics. A veto holds the
        # previous target rather than clipping, because there is no
        # meaningful "nearest safe" joint configuration to fall back to.
        if self.fk_check is not None:
            try:
                tcp_z = self.fk_check(target)
            except Exception as exc:  # FK must never take the robot down
                self.stats["floor_vetoed"] += 1
                return self._hold(now, f"FK check failed: {exc}")
            if tcp_z < self.min_tcp_height:
                self.stats["floor_vetoed"] += 1
                return self._hold(
                    now,
                    f"TCP z={tcp_z * 100:.1f}cm below floor "
                    f"{self.min_tcp_height * 100:.0f}cm",
                    allow_gripper_close=True)

        # Commit. accepted=True because the *input* was trustworthy; any
        # entries in `clamped` describe output shaping, which is normal.
        self.prev_velocity = (target - self.prev_target) / dt if dt > 0 \
            else np.zeros(6)
        self.prev_target = target

        return FilterResult(target=target.copy(), accepted=True,
                            clamped=clamped)

    # ── Internals ────────────────────────────────────────────────

    def _hold(self, now, reason, *, allow_gripper_close=False):
        """Hold the previous target, or request disengage if input is stale.

        Holding decays the stored velocity to zero so that when good input
        resumes, acceleration clamping ramps up from rest instead of
        assuming the robot is still moving at the pre-dropout speed.
        """
        # ── 3. Staleness ─────────────────────────────────────────
        if self.last_valid_time is not None and \
                now - self.last_valid_time > self.stale_timeout:
            self.stats["disengaged"] += 1
            return FilterResult(
                target=None, accepted=False, disengage=True,
                reason=f"input stale for {now - self.last_valid_time:.2f}s "
                       f"(> {self.stale_timeout:.2f}s): {reason}")

        self.prev_velocity = np.zeros(6)
        return FilterResult(target=self.prev_target.copy(),
                            accepted=False, clamped=["hold"], reason=reason,
                            allow_gripper_close=allow_gripper_close)

    def summary(self):
        """One-line diagnostic string for the teleop status output."""
        s = self.stats
        return (f"frames={s['frames']} invalid={s['invalid']} "
                f"jump={s['jump_rejected']} vel={s['velocity_clamped']} "
                f"acc={s['acceleration_clamped']} lim={s['limit_clipped']} "
                f"floor={s['floor_vetoed']}")


# ── Selftest ───────────────────────────────────────────────────────
# Run with: python -m teleop.real.safety --selftest
#
# These are the checks that must hold before any target reaches hardware.
# They run with no robot, no serial port and no network.

def _selftest():
    passed, failed = [], []

    def check(name, cond, detail=""):
        (passed if cond else failed).append(name)
        mark = "PASS" if cond else "FAIL"
        print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))

    home = np.zeros(6)
    dt = config.CONTROL_DT

    print("\n[1] velocity clamp")
    # Isolate stage 4: a huge acceleration budget means stage 5 does not
    # limit the first frame, and a target far enough away that the braking
    # cap is above the flat velocity limit.
    f = SafetyFilter(max_acceleration=1e6)
    f.reset(home)
    # Just under the jump threshold, so stage 2 passes it to stage 4.
    r = f.filter(home + np.radians(14.0), dt=dt)
    moved = abs(r.target[0] - home[0])
    check("clamped to max_velocity*dt",
          np.isclose(moved, config.MAX_JOINT_VELOCITY * dt, rtol=1e-6),
          f"moved {np.degrees(moved):.3f}°, "
          f"limit {np.degrees(config.MAX_JOINT_VELOCITY * dt):.3f}°")
    check("velocity clamp reported", "velocity" in r.clamped, str(r.clamped))

    # Sustained fast request must never exceed the velocity limit.
    peak = 0.0
    for _ in range(200):
        r = f.filter(f.prev_target + np.radians(14.0), dt=dt)
        peak = max(peak, abs(f.prev_velocity[0]))
    check("sustained velocity never exceeds limit",
          peak <= config.MAX_JOINT_VELOCITY + 1e-9,
          f"peak={peak:.4f} rad/s, limit={config.MAX_JOINT_VELOCITY}")

    print("\n[2] acceleration clamp")
    f = SafetyFilter(max_velocity=100.0)  # disable velocity stage
    f.reset(home)
    r = f.filter(home + np.radians(14.0), dt=dt)
    v1 = f.prev_velocity[0]
    check("first-frame velocity within accel budget",
          v1 <= config.MAX_JOINT_ACCELERATION * dt + 1e-9,
          f"v={v1:.4f} rad/s, budget={config.MAX_JOINT_ACCELERATION * dt:.4f}")
    check("acceleration clamp reported", "acceleration" in r.clamped,
          str(r.clamped))

    print("\n[3] single-frame jump rejection")
    # Stage 2 measures against the previous *input*, so it needs one good
    # frame to establish a reference. The first frame after reset() can
    # never be a jump — there is nothing for it to be discontinuous from.
    f = SafetyFilter()
    f.reset(home)
    r = f.filter(home, dt=dt)
    check("first frame is not a jump", f.stats["jump_rejected"] == 0)
    # Must exceed the frame budget, which is max(MAX_FRAME_JUMP,
    # MAX_INPUT_VELOCITY * dt) — at low control rates the velocity term wins,
    # so a fixed 20° is not necessarily a jump. Use 3x the budget.
    jump = 3 * max(config.MAX_FRAME_JUMP, config.MAX_INPUT_VELOCITY * dt)
    r = f.filter(home + jump, dt=dt)
    check("jump held previous target", np.allclose(r.target, home), r.reason)
    check("jump not accepted", not r.accepted)
    check("jump counted", f.stats["jump_rejected"] == 1)
    # A corrupt packet must not become the new reference, or the next good
    # frame looks like a jump back to where the arm already is.
    r = f.filter(home, dt=dt)
    check("next good frame accepted", r.accepted, r.reason)
    check("no second rejection", f.stats["jump_rejected"] == 1)

    print("\n[3b] jump budget scales with the frame gap")
    f = SafetyFilter(max_tracking_lag=np.radians(1000.0))
    f.reset(home)
    f.filter(home, dt=dt)
    # Expressed as multiples of the configured input-speed limit rather than
    # fixed degrees, so this tests the scaling property at any control rate.
    gap = 5 * dt
    feasible = config.MAX_INPUT_VELOCITY * gap * 0.6   # 60% of the budget
    f.filter(home + feasible, dt=gap)
    check("large step across a long gap accepted",
          f.stats["jump_rejected"] == 0, f"{f.stats['jump_rejected']}")
    # Well past the single-frame budget, whichever of its two terms dominates
    # at this control rate — no arm produces a step this large.
    budget = max(config.MAX_FRAME_JUMP, config.MAX_INPUT_VELOCITY * dt)
    f.filter(home + feasible + 3 * budget, dt=dt)
    check("impossible step in one frame rejected",
          f.stats["jump_rejected"] == 1)

    print("\n[3c] tracking lag disengages instead of stalling")
    f = SafetyFilter()
    f.reset(home)
    cmd = home.copy()
    now = 1000.0
    res = None
    # Operator drives at 60°/s, twice the 29°/s cap. The filter must track
    # (not reject) until the accumulated lag becomes unsafe, then disengage.
    for _ in range(2000):
        now += dt
        cmd = cmd + np.radians([60.0, 0, 0, 0, 0, 0]) * dt
        r = f.filter(cmd, dt=dt, now=now)
        if r.disengage:
            res = r.reason
            break
    check("disengaged on excessive lag", res is not None, res or "never")
    check("no false jump rejections while tracking",
          f.stats["jump_rejected"] == 0, f"{f.stats['jump_rejected']}")
    check("disengage carries no target", r.target is None)

    print("\n[3d] brisk-but-feasible motion tracks without complaint")
    f = SafetyFilter()
    f.reset(home)
    cmd = home.copy()
    now = 1000.0
    bad = 0
    # Drive at 85% of the velocity cap for 4 seconds of simulated time. Both
    # the speed and the frame count are derived from config so this holds at
    # any control rate; the distance stays inside the joint limits.
    speed = config.MAX_JOINT_VELOCITY * 0.85
    duration = 4.0
    frames = int(round(duration / dt))
    for _ in range(frames):
        now += dt
        cmd[0] += speed * dt
        r = f.filter(cmd, dt=dt, now=now)
        if r.disengage or not r.accepted:
            bad += 1
    lag_deg = np.degrees(cmd[0] - f.prev_target[0])
    expected_deg = np.degrees(speed * duration)
    check("no frame rejected or disengaged", bad == 0, f"{bad} bad frames")
    check("travelled the commanded distance",
          abs(np.degrees(f.prev_target[0] - home[0]) - expected_deg) < 3.0,
          f"{np.degrees(f.prev_target[0] - home[0]):.2f}° "
          f"of {expected_deg:.0f}°")
    # The residual lag is the distance lost while accelerating from rest:
    # v*t/2 = v²/(2a). It must stay bounded, not accumulate.
    #
    # That is a continuous-time result; a discrete limiter ramping in steps of
    # a*dt lands within about one frame of travel of it, so the tolerance has
    # to scale with dt rather than being a fixed 0.5°. At 500 Hz the error is
    # under 0.05°; at 25 Hz it is close to a degree, and neither is a fault.
    predicted = np.degrees(speed ** 2 / (2 * config.MAX_JOINT_ACCELERATION))
    tol = np.degrees(speed * dt) + 0.1
    check("steady lag matches the startup ramp loss",
          abs(lag_deg - predicted) < tol,
          f"{lag_deg:.3f}° vs predicted {predicted:.3f}° (tol {tol:.3f}°)")

    print("\n[4] invalid input handling")
    f = SafetyFilter()
    f.reset(home)
    r = f.filter(None, dt=dt)
    check("None held previous target", np.allclose(r.target, home), r.reason)
    r = f.filter(np.array([np.nan] * 6), dt=dt)
    check("NaN held previous target", np.allclose(r.target, home), r.reason)
    r = f.filter(np.zeros(3), dt=dt)
    check("wrong shape held previous target", np.allclose(r.target, home),
          r.reason)

    print("\n[5] staleness → disengage")
    f = SafetyFilter()
    t0 = 1000.0
    f.reset(home)
    f.last_valid_time = t0
    r = f.filter(None, dt=dt, now=t0 + 0.1)
    check("within timeout does not disengage", not r.disengage)
    r = f.filter(None, dt=dt, now=t0 + config.STALE_INPUT_TIMEOUT + 0.01)
    check("past timeout disengages", r.disengage, r.reason)
    check("disengage sends no target", r.target is None)

    print("\n[6] software joint limits")
    # Walk far past the limit at a rate the velocity stage allows, so the
    # limit stage is what stops it.
    f = SafetyFilter()
    start = np.full(6, config.JOINT_LIMITS_UPPER[0] - np.radians(0.1))
    f.reset(start)
    for _ in range(50):
        r = f.filter(start + np.radians(10.0), dt=dt)
    check("never exceeds upper limit",
          bool(np.all(r.target <= config.JOINT_LIMITS_UPPER + 1e-9)),
          f"max={np.degrees(r.target.max()):.2f}°, "
          f"limit={np.degrees(config.JOINT_LIMITS_UPPER[0]):.2f}°")
    check("limit clip reported", f.stats["limit_clipped"] > 0)

    print("\n[7] TCP floor veto")
    # Stub FK: joint 1 below -0.5 rad means the tool is under the table.
    def fake_fk(q):
        return 0.5 if q[1] > -0.5 else -0.1

    f = SafetyFilter(fk_check=fake_fk)
    f.reset(home)
    r = f.filter(home + np.array([0, -0.1, 0, 0, 0, 0]), dt=dt)
    check("safe pose accepted", r.target is not None and not r.disengage)

    # Walk joint 1 down toward the floor in increments the jump-rejection
    # stage accepts, so the veto is what stops it rather than stage 2.
    # Feed a fresh timestamp each frame so held frames do not trip the
    # staleness timeout while the filter is pushing against the floor.
    # Frame count derived from the distance to cover and the per-frame step,
    # so this reaches the floor at any control rate (a fixed 400 frames is
    # not enough travel when the rate limiter caps each frame at v*dt).
    # Walk an independent accumulator, not prev_target. Two constraints make
    # this the only rate-independent option:
    #   - relative to prev_target, the braking cap (v <= sqrt(2a|error|))
    #     shrinks each step as the gap closes, so travel per frame is not a
    #     constant and no frame count is correct at every rate;
    #   - a fixed absolute goal far below the floor would exceed stage 2's
    #     single-frame budget and be rejected as a corrupt packet.
    # An accumulator advancing at 90% of the velocity cap avoids both: it is
    # always feasible, so travel per frame is exactly the step.
    t = 2000.0
    travel = 0.6                        # rad to cover before the FK stub trips
    step = config.MAX_JOINT_VELOCITY * dt * 0.9
    cmd = f.prev_target.copy()
    n = int(travel / step) + 50
    for _ in range(n):
        t += dt
        cmd = cmd + np.array([0.0, -step, 0.0, 0.0, 0.0, 0.0])
        r = f.filter(cmd, dt=dt, now=t)
        if f.stats["floor_vetoed"] > 0:
            break
    check("below-floor target vetoed", f.stats["floor_vetoed"] > 0, r.reason)
    check("veto holds last safe target", r.target is not None,
          "held target, did not send None")
    check("veto never crosses the floor", fake_fk(r.target) >= 0.0,
          f"fk={fake_fk(r.target):.2f}, J1={r.target[1]:.3f} rad")

    # Continued pressure against the floor must keep vetoing, never leak
    # a single frame through.
    leaked = 0
    for _ in range(200):
        t += dt
        r = f.filter(f.prev_target + np.array([0, -0.02, 0, 0, 0, 0]),
                     dt=dt, now=t)
        if r.target is not None and fake_fk(r.target) < 0.0:
            leaked += 1
    check("sustained floor pressure never leaks", leaked == 0,
          f"{leaked} frames crossed the floor")

    print("\n[8] FK exception is contained")
    def broken_fk(q):
        raise ValueError("simulated FK failure")

    f = SafetyFilter(fk_check=broken_fk)
    f.reset(home)
    r = f.filter(home + np.radians(1.0), dt=dt)
    check("FK exception held target, did not raise",
          r.target is not None and not r.accepted, r.reason)

    print("\n[9] reset() seeds from measured position")
    f = SafetyFilter()
    measured = np.array([0.1, -1.5, 1.2, -0.3, 0.7, 0.0])
    f.reset(measured)
    check("prev_target == measured", np.allclose(f.prev_target, measured))
    check("prev_velocity zeroed", np.allclose(f.prev_velocity, 0.0))
    try:
        SafetyFilter().filter(home)
        check("filter() before reset() raises", False, "no exception")
    except RuntimeError:
        check("filter() before reset() raises", True)

    print("\n[10] steady tracking converges (no limit cycle)")
    # The property that matters for teleop feel: a constant-velocity input
    # must settle to that exact velocity with a bounded, constant lag —
    # not oscillate around it. An earlier revision limit-cycled here
    # because velocity was derived as error/dt with no braking cap.
    f = SafetyFilter()
    f.reset(home)
    commanded_v = config.MAX_JOINT_VELOCITY * 0.5
    per_frame = commanded_v * dt
    q = home.copy()
    accepted = 0
    lags = []
    # Duration-based, not a fixed frame count: at low control rates 300 frames
    # would drive past the software joint limit, and the limiter would then
    # correctly settle at zero velocity — measuring the wrong thing.
    total = 3.0                          # s of travel, well inside the limits
    settle = 2.0                         # s before we start sampling lag
    n_frames = int(round(total / dt))
    settle_frame = int(round(settle / dt))
    for i in range(n_frames):
        q = q + per_frame
        r = f.filter(q, dt=dt)
        if r.accepted:
            accepted += 1
        if i >= settle_frame:
            lags.append(q[0] - r.target[0])

    check("all frames accepted (input never rejected)", accepted == n_frames,
          f"{accepted}/{n_frames}")
    check("velocity converges to commanded",
          np.isclose(f.prev_velocity[0], commanded_v, rtol=1e-4),
          f"settled v={f.prev_velocity[0]:.5f}, commanded={commanded_v:.5f}")
    lag_spread = max(lags) - min(lags)
    check("following lag is constant, not oscillating",
          lag_spread < 1e-6,
          f"lag={np.degrees(lags[-1]):.3f}° spread={lag_spread:.2e}")
    check("following lag stays small",
          abs(lags[-1]) < np.radians(2.0),
          f"{np.degrees(lags[-1]):.3f}°")

    print("\n[11] recovery after a dropout")
    # Real failure mode: a few dropped Dynamixel packets mid-motion. The
    # filter must hold, then resume from rest without a lurch.
    f = SafetyFilter()
    f.reset(home)
    t = 3000.0
    q = home.copy()
    for _ in range(int(round(1.0 / dt))):     # 1 s to get up to speed
        t += dt
        q = q + per_frame
        f.filter(q, dt=dt, now=t)
    moving_v = f.prev_velocity[0]
    # Half the stale-input timeout, in whole frames — a fixed 10 frames is
    # 0.4 s at 25 Hz, which is past the timeout and *should* disengage.
    dropout_frames = max(1, int((config.STALE_INPUT_TIMEOUT * 0.5) / dt))
    for _ in range(dropout_frames):
        t += dt
        q = q + per_frame
        r = f.filter(None, dt=dt, now=t)
    check("dropout does not disengage below timeout", not r.disengage)
    check("dropout zeroes stored velocity", np.allclose(f.prev_velocity, 0.0),
          "prevents resuming at the pre-dropout speed")
    t += dt
    r = f.filter(q, dt=dt, now=t)
    resume_v = f.prev_velocity[0]
    check("resume is acceleration-limited, not a lurch",
          resume_v <= config.MAX_JOINT_ACCELERATION * dt + 1e-9,
          f"resume v={resume_v:.4f} (was {moving_v:.4f} before dropout)")

    print("\n" + "=" * 58)
    print(f"  {len(passed)} passed, {len(failed)} failed")
    if failed:
        for name in failed:
            print(f"    FAILED: {name}")
    print("=" * 58)
    return 0 if not failed else 1


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        print("=" * 58)
        print("  SafetyFilter selftest (no hardware required)")
        print("=" * 58)
        print(f"  max_velocity     = {config.MAX_JOINT_VELOCITY} rad/s "
              f"({np.degrees(config.MAX_JOINT_VELOCITY):.0f}°/s)")
        print(f"  max_acceleration = {config.MAX_JOINT_ACCELERATION} rad/s²")
        print(f"  joint limits     = ±{np.degrees(config.JOINT_LIMITS_UPPER[0]):.0f}°")
        print(f"  max_frame_jump   = {np.degrees(config.MAX_FRAME_JUMP):.0f}°")
        print(f"  stale_timeout    = {config.STALE_INPUT_TIMEOUT}s")
        print(f"  min_tcp_height   = {config.MIN_TCP_HEIGHT * 100:.0f}cm")
        sys.exit(_selftest())
    print(__doc__)
    print("Run with --selftest to verify the filter.")
