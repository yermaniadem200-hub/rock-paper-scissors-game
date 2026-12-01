import io
import math
import random
import threading
import time
import wave
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np

try:
    import winsound
except ImportError:
    winsound = None

FRAME_W, FRAME_H = 960, 540
STEP = 0.8
SHOOT_DELAY = 0.7
CAPTURE_WINDOW = 0.3
HOLD_FRAMES = 25

ANIM_INTRO = 0.45
ANIM_MOVE = 0.55
ANIM_IMPACT = 0.9
RESULT_TIME = 4.2

MOVES = ("ROCK", "PAPER", "SCISSORS")
BEATS = {"ROCK": "SCISSORS", "PAPER": "ROCK", "SCISSORS": "PAPER"}

GREEN = (57, 255, 20)
PINK = (147, 20, 255)
YELLOW = (0, 255, 255)
RED = (80, 80, 255)
WHITE = (255, 255, 255)
CYAN = (255, 220, 80)
NAVY = (18, 12, 8)
GLASS = (42, 34, 24)
FONT = cv2.FONT_HERSHEY_SIMPLEX

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)

GHOST_BOTS = (
    {"name": "SPARK", "title": "THE BEGINNER", "accuracy": 0.12, "color": (255, 210, 90), "mark": "1"},
    {"name": "ECHO", "title": "PATTERN TAPPER", "accuracy": 0.24, "color": (255, 175, 90), "mark": "2"},
    {"name": "NOVA", "title": "MOVE READER", "accuracy": 0.36, "color": (255, 120, 180), "mark": "3"},
    {"name": "BYTE", "title": "LOGIC UNIT", "accuracy": 0.48, "color": (255, 90, 255), "mark": "4"},
    {"name": "MIRAGE", "title": "YOUR SHADOW", "accuracy": 0.58, "color": (210, 100, 255), "mark": "5"},
    {"name": "GLITCH", "title": "HABIT HUNTER", "accuracy": 0.68, "color": (150, 120, 255), "mark": "6"},
    {"name": "KAIROS", "title": "TIMING ENGINE", "accuracy": 0.76, "color": (100, 170, 255), "mark": "7"},
    {"name": "VANTA", "title": "MIND MACHINE", "accuracy": 0.84, "color": (90, 220, 255), "mark": "8"},
    {"name": "NIGHT-9", "title": "THE REFLECTION", "accuracy": 0.91, "color": (90, 255, 220), "mark": "9"},
    {"name": "NULL", "title": "YOU, PERFECTED", "accuracy": 0.97, "color": (80, 255, 150), "mark": "0"},
)


def counter_move(move):
    if move is None:
        return random.choice(MOVES)
    return {"ROCK": "PAPER", "PAPER": "SCISSORS", "SCISSORS": "ROCK"}[move]


def predict_player_move(history, level):
    if not history:
        return random.choice(MOVES)
    if len(history) == 1:
        return history[-1]

    scores = {move: 0.0 for move in MOVES}
    for index, move in enumerate(history):
        scores[move] += 1.0 + 0.08 * index

    context_size = min(5, max(1, level // 2))
    if len(history) > context_size:
        context = tuple(history[-context_size:])
        followers = {move: 0.0 for move in MOVES}
        for i in range(context_size, len(history)):
            if tuple(history[i - context_size:i]) == context:
                followers[history[i]] += 1.0
        if sum(followers.values()) > 0:
            for move, weight in followers.items():
                scores[move] += weight * (1.5 + level * 0.16)

    if len(history) >= 2:
        previous = history[-1]
        followers = Counter(history[i] for i in range(1, len(history))
                            if history[i - 1] == previous)
        for move, weight in followers.items():
            scores[move] += weight * (0.8 + level * 0.08)

    # Turn repetition is surprisingly common in RPS. Higher levels give it more weight.
    repeats = Counter(history[i] for i in range(1, len(history))
                      if history[i] == history[i - 1])
    for move, weight in repeats.items():
        scores[move] += weight * level * 0.025

    return max(MOVES, key=lambda move: (scores[move], random.random()))


def play_samples(samples, sample_rate=22050):
    if winsound is None:
        return

    samples = np.asarray(samples, dtype=np.float32)
    if samples.size == 0:
        return
    pcm = np.asarray(np.clip(samples, -1.0, 1.0) * 32767, dtype=np.int16).tobytes()

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)

    threading.Thread(
        target=winsound.PlaySound,
        args=(buffer.getvalue(), winsound.SND_MEMORY),
        daemon=True,
    ).start()


def play_tone(frequency, duration=70):
    sample_rate = 22050
    sample_count = int(sample_rate * duration / 1000)
    t = np.arange(sample_count) / sample_rate
    samples = 0.28 * np.sin(2 * np.pi * frequency * t)
    fade_count = min(int(sample_rate * 0.006), sample_count // 2)
    if fade_count:
        samples[:fade_count] *= np.linspace(0, 1, fade_count)
        samples[-fade_count:] *= np.linspace(1, 0, fade_count)
    play_samples(samples, sample_rate)


def play_impact_sound(result):
    if winsound is None:
        return

    sample_rate = 22050
    duration = 0.25
    t = np.arange(int(sample_rate * duration)) / sample_rate
    rng = np.random.default_rng()

    if result["outcome"] == "VOID":
        samples = 0.24 * np.sin(2 * np.pi * (180 - 90 * t / duration) * t)
        samples *= np.exp(-t * 10)
    elif result["outcome"] == "DRAW":
        samples = 0.2 * (np.sin(2 * np.pi * 660 * t) + np.sin(2 * np.pi * 880 * t))
        samples *= np.exp(-t * 13)
    else:
        winner = result["player"] if result["outcome"] == "WIN" else result["cpu"]
        if winner == "ROCK":
            crack = rng.normal(0, 1, len(t)) * np.exp(-t * 48)
            rumble = (np.sin(2 * np.pi * 92 * t) + 0.5 * np.sin(2 * np.pi * 145 * t))
            samples = 0.42 * crack + 0.36 * rumble * np.exp(-t * 13)
        elif winner == "SCISSORS":
            start_hz, end_hz = 1900, 420
            phase = 2 * np.pi * (start_hz * t +
                                  (end_hz - start_hz) * t * t / (2 * duration))
            swish = np.sin(phase) * np.sin(np.pi * t / duration)
            click = rng.normal(0, 1, len(t)) * np.exp(-t * 75)
            samples = 0.45 * swish + 0.12 * click
        else:
            rustle = rng.normal(0, 1, len(t))
            rustle *= np.exp(-t * 8) * (0.45 + 0.55 * np.sin(2 * np.pi * 24 * t) ** 2)
            thump = np.sin(2 * np.pi * 250 * t) * np.exp(-t * 17)
            samples = 0.2 * rustle + 0.22 * thump

    fade_count = int(sample_rate * 0.008)
    samples[:fade_count] *= np.linspace(0, 1, fade_count)
    samples[-fade_count:] *= np.linspace(1, 0, fade_count)
    play_samples(samples, sample_rate)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_move(lm):
    p = lm.landmark
    wrist = p[0]
    up = [dist(p[tip], wrist) > dist(p[pip], wrist) * 1.1
          for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]
    index, middle, ring, pinky = up
    if sum(up) >= 3:
        return "PAPER"
    if index and middle and not ring and not pinky:
        return "SCISSORS"
    if not any(up):
        return "ROCK"
    return "NONE"


class Game:
    def __init__(self, rng=None):
        self.rng = rng or random.Random()
        self.state = "WAIT"
        self.player = 0
        self.cpu = 0
        self.draws = 0
        self.hold = 0
        self.t0 = 0.0
        self.t_result = 0.0
        self.hist = deque()
        self.result = None
        self.log = []
        self.sound_enabled = winsound is not None
        self.ghost_mode = False
        self.ghost_level = 1
        self.normal_ghost_level = 5
        self.tower_mode = False
        self.selected_level = 1
        self.unlocked_level = 1
        self.highest_cleared = 0
        self.series_player = 0
        self.series_cpu = 0
        self.match_outcome = None
        self.player_history = deque()
        self.prediction = None

    def reset_scores(self):
        self.player = self.cpu = self.draws = 0
        self.series_player = self.series_cpu = 0
        self.hist.clear()
        self.log.clear()

    def start(self, now):
        if self.tower_mode and self.state == "MENU":
            self.ghost_level = self.selected_level
            self.series_player = 0
            self.series_cpu = 0
            self.match_outcome = None
        self.state = "COUNT"
        self.t0 = now
        self.hist.clear()
        self.result = None

    def update(self, now, gesture, hand_present):
        if self.state == "WAIT":
            self.hold = self.hold + 1 if hand_present else 0
            if self.hold >= HOLD_FRAMES:
                self.start(now)
        elif self.state == "COUNT":
            self.hist.append((now, gesture))
            if now - self.t0 >= 3 * STEP + SHOOT_DELAY:
                self.resolve(now)
        elif self.state == "RESULT":
            if now - self.t_result >= RESULT_TIME:
                if self.tower_mode and (self.series_player >= 2 or self.series_cpu >= 2):
                    if self.series_player >= 2:
                        self.match_outcome = "CLEARED"
                        self.highest_cleared = max(self.highest_cleared, self.ghost_level)
                        self.unlocked_level = min(10, max(self.unlocked_level, self.ghost_level + 1))
                        self.selected_level = min(self.ghost_level + 1, self.unlocked_level)
                    else:
                        self.match_outcome = "RETRY"
                        self.selected_level = self.ghost_level
                    self.state = "MENU"
                else:
                    self.state = "WAIT"
                    self.hold = 0

    def countdown_label(self, now):
        e = now - self.t0
        return str(3 - int(e / STEP)) if e < 3 * STEP else "SHOOT!"

    def resolve(self, now):
        recent = [g for t, g in self.hist
                  if now - t <= CAPTURE_WINDOW and g in MOVES]
        if not recent:
            self.result = {"player": None, "cpu": None, "outcome": "VOID"}
        else:
            player = Counter(recent).most_common(1)[0][0]
            if self.tower_mode or self.ghost_mode:
                level = self.ghost_level if self.tower_mode else self.normal_ghost_level
                self.prediction = predict_player_move(list(self.player_history), level)
                cpu = counter_move(self.prediction)
                accuracy = GHOST_BOTS[level - 1]["accuracy"]
                if self.rng.random() > accuracy:
                    cpu = self.rng.choice([m for m in MOVES if m != cpu])
            else:
                cpu = self.rng.choice(MOVES)
                self.prediction = None
            self.player_history.append(player)
            if player == cpu:
                outcome = "DRAW"
                self.draws += 1
            elif BEATS[player] == cpu:
                outcome = "WIN"
                self.player += 1
                if self.tower_mode:
                    self.series_player += 1
            else:
                outcome = "LOSE"
                self.cpu += 1
                if self.tower_mode:
                    self.series_cpu += 1
            self.result = {"player": player, "cpu": cpu, "outcome": outcome}
        self.log.append(self.result)
        self.state = "RESULT"
        self.t_result = now


ROCK_OUTLINE = [(-0.45, 0.1), (-0.3, -0.3), (0.05, -0.45), (0.4, -0.25),
                (0.48, 0.15), (0.25, 0.42), (-0.2, 0.45)]
PIVOT = (0.0, -0.142)


def _rot(p, deg, origin):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y = p[0] - origin[0], p[1] - origin[1]
    return (origin[0] + x * c - y * s, origin[1] + x * s + y * c)


def icon_prims(kind, snip=0.0):
    if kind == "ROCK":
        return [("poly", ROCK_OUTLINE, True),
                ("poly", [(-0.22, 0.08), (-0.06, 0.2), (-0.14, 0.33)], False),
                ("poly", [(0.14, -0.22), (0.27, -0.08)], False)]
    if kind == "PAPER":
        l, t, r, b, f = -0.35, -0.48, 0.35, 0.48, 0.22
        prims = [("poly", [(l, t), (r - f, t), (r, t + f), (r, b), (l, b)], True),
                 ("poly", [(r - f, t), (r - f, t + f), (r, t + f)], False)]
        for y in (-0.05, 0.15, 0.35):
            prims.append(("poly", [(l + 0.12, y), (r - 0.12, y)], False))
        return prims
    a_top = _rot((-0.3, -0.5), -snip, PIVOT)
    b_top = _rot((0.3, -0.5), snip, PIVOT)
    return [("poly", [PIVOT, a_top], False),
            ("poly", [PIVOT, (0.22, 0.12)], False),
            ("poly", [PIVOT, b_top], False),
            ("poly", [PIVOT, (-0.22, 0.12)], False),
            ("circle", (-0.22, 0.3), 0.15),
            ("circle", (0.22, 0.3), 0.15)]


def transform(points, cx, cy, s, angle, scale):
    a = math.radians(angle)
    c, sn = math.cos(a), math.sin(a)
    return [(cx + (x * c - y * sn) * scale * s, cy + (x * sn + y * c) * scale * s)
            for x, y in points]


def draw_prims(layer, core, prims, cx, cy, s, color, alpha=1.0, angle=0.0,
               scale=1.0, occlude=False, k=1.0):
    if alpha <= 0.01:
        return
    th = max(3, round(7 * k))
    cth = max(1, round(2 * k))
    col = tuple(int(c * alpha) for c in color)
    wcol = (int(255 * alpha),) * 3
    for kind, *rest in prims:
        if kind == "poly":
            pts, closed = rest
            arr = np.array(transform(pts, cx, cy, s, angle, scale), np.int32).reshape(-1, 1, 2)
            if occlude and closed:
                cv2.fillPoly(layer, [arr], 0)
                cv2.fillPoly(core, [arr], 0)
            cv2.polylines(layer, [arr], closed, col, th, cv2.LINE_AA)
            cv2.polylines(core, [arr], closed, wcol, cth, cv2.LINE_AA)
        else:
            center, r = rest
            c = transform([center], cx, cy, s, angle, scale)[0]
            c = (int(c[0]), int(c[1]))
            rad = max(1, int(r * s * scale))
            cv2.circle(layer, c, rad, col, th, cv2.LINE_AA)
            cv2.circle(core, c, rad, wcol, cth, cv2.LINE_AA)


def to_segments(prims):
    segs = []
    for kind, *rest in prims:
        if kind == "poly":
            pts, closed = rest
            for i in range(len(pts) - 1):
                segs.append((pts[i], pts[i + 1]))
            if closed:
                segs.append((pts[-1], pts[0]))
        else:
            (x, y), r = rest
            for i in range(12):
                a0 = 2 * math.pi * i / 12
                a1 = 2 * math.pi * (i + 1) / 12
                segs.append(((x + r * math.cos(a0), y + r * math.sin(a0)),
                             (x + r * math.cos(a1), y + r * math.sin(a1))))
    return segs


def draw_shatter(layer, core, prims, cx, cy, s, color, u, impact, k):
    alpha = max(0.0, 1.0 - u * 1.1)
    if alpha <= 0:
        return
    rng = np.random.default_rng(5)
    th = max(2, round(5 * k))
    cth = max(1, round(2 * k))
    col = tuple(int(c * alpha) for c in color)
    wcol = (int(255 * alpha),) * 3
    for a, b in to_segments(prims):
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        away = np.array([mid[0] - impact[0], mid[1] - impact[1]])
        n = np.linalg.norm(away)
        away = away / n if n > 1e-6 else np.array([1.0, 0.0])
        vel = away * rng.uniform(0.5, 1.4) + rng.normal(0, 0.35, 2)
        spin = math.radians(rng.uniform(-220, 220)) * u
        hx, hy = (b[0] - a[0]) / 2, (b[1] - a[1]) / 2
        c_, s_ = math.cos(spin), math.sin(spin)
        hx, hy = hx * c_ - hy * s_, hx * s_ + hy * c_
        mx = mid[0] + vel[0] * u * 1.3
        my = mid[1] + vel[1] * u * 1.3 + 0.8 * u * u
        p1 = (int(cx + (mx - hx) * s), int(cy + (my - hy) * s))
        p2 = (int(cx + (mx + hx) * s), int(cy + (my + hy) * s))
        cv2.line(layer, p1, p2, col, th, cv2.LINE_AA)
        cv2.line(core, p1, p2, wcol, cth, cv2.LINE_AA)


def flash(layer, core, center, radius, alpha, color=WHITE):
    if alpha <= 0 or radius <= 0:
        return
    c = (int(center[0]), int(center[1]))
    col = tuple(int(v * alpha) for v in color)
    cv2.circle(layer, c, int(radius), col, 6, cv2.LINE_AA)
    cv2.circle(core, c, int(radius), (int(255 * alpha),) * 3, 2, cv2.LINE_AA)


def blit_add(dst, src, y0):
    n = src.shape[0]
    a, b = max(0, y0), min(dst.shape[0], y0 + n)
    if b > a:
        dst[a:b] = cv2.add(dst[a:b], src[a - y0:b - y0])


def clamp01(x):
    return max(0.0, min(1.0, x))


def ease_in(x):
    return x * x


def ease_out(x):
    return 1 - (1 - x) ** 2


def lerp(a, b, u):
    return a + (b - a) * u


T_HIT = ANIM_INTRO + ANIM_MOVE


def draw_result(layer, core, res, t, w, h, k):
    s = 0.34 * h
    cy = h * 0.52
    xl, xr = w * 0.22, w * 0.78
    p_kind, c_kind, outcome = res["player"], res["cpu"], res["outcome"]

    ia = ease_out(clamp01(t / ANIM_INTRO))
    sc = 0.7 + 0.3 * ia
    u = ease_in(clamp01((t - ANIM_INTRO) / ANIM_MOVE))
    hit = t >= T_HIT
    v = clamp01((t - T_HIT) / ANIM_IMPACT)
    shake = 0.0

    def icon(kind, x, color, angle=0.0, scale=1.0, snip=0.0, occlude=False):
        draw_prims(layer, core, icon_prims(kind, snip), x, cy, s, color,
                   ia, angle, scale * sc, occlude, k)

    if outcome == "DRAW":
        gap = 0.55 * s
        back = ease_out(v) * 0.6 * s if hit else 0.0
        icon(p_kind, lerp(xl, w / 2 - gap, u) - back, GREEN)
        icon(c_kind, lerp(xr, w / 2 + gap, u) + back, PINK)
        if hit:
            flash(layer, core, (w / 2, cy), lerp(0.1 * s, 0.6 * s, v), 1 - v)
            shake = 10 * k * max(0.0, 1 - v * 2.5)
        return shake

    player_wins = outcome == "WIN"
    w_kind = p_kind if player_wins else c_kind
    l_kind = c_kind if player_wins else p_kind
    w_color = GREEN if player_wins else PINK
    l_color = PINK if player_wins else GREEN
    xw0 = xl if player_wins else xr
    xlz = xr if player_wins else xl
    sign = 1 if player_wins else -1

    if w_kind == "ROCK":
        xt = xlz - sign * 0.8 * s
        xw = lerp(xw0, xt, u)
        if not hit:
            icon(l_kind, xlz, l_color)
        else:
            xw += -sign * 0.18 * s * math.sin(min(1.0, v * 3) * math.pi)
            draw_shatter(layer, core, icon_prims(l_kind), xlz, cy, s * sc, l_color,
                         v, (-sign * 0.4, 0.0), k)
            flash(layer, core, (xlz - sign * 0.4 * s, cy), lerp(0.1 * s, 0.8 * s, v), 1 - v * 2)
            shake = 14 * k * max(0.0, 1 - v * 2.5)
        icon(w_kind, xw, w_color, angle=sign * 360 * u)

    elif w_kind == "SCISSORS":
        entry = xlz - sign * 0.95 * s
        exit_ = xlz + sign * 0.95 * s
        face = sign * 90
        if not hit:
            icon(l_kind, xlz, l_color)
            icon(w_kind, lerp(xw0, entry, u), w_color, angle=face * u)
        else:
            vc = clamp01(v / 0.6)
            xw = lerp(entry, exit_, vc)
            snip = 22 * (0.5 - 0.5 * math.cos(vc * 2 * math.pi * 3))
            tmp_l = np.zeros_like(layer)
            tmp_c = np.zeros_like(core)
            draw_prims(tmp_l, tmp_c, icon_prims(l_kind), xlz, cy, s, l_color,
                       ia, 0.0, sc, False, k)
            cut = int(cy)
            d = int(0.38 * s * ease_out(clamp01((v - 0.5) / 0.5)))
            blit_add(layer, tmp_l[:cut], -d)
            blit_add(layer, tmp_l[cut:], cut + d)
            blit_add(core, tmp_c[:cut], -d)
            blit_add(core, tmp_c[cut:], cut + d)
            a = (int(entry), int(cy))
            b = (int(xw), int(cy))
            cv2.line(layer, a, b, tuple(int(c * 0.9) for c in w_color), max(3, round(5 * k)), cv2.LINE_AA)
            cv2.line(core, a, b, WHITE, max(1, round(2 * k)), cv2.LINE_AA)
            icon(w_kind, xw, w_color, angle=face, snip=snip)

    else:
        xw = lerp(xw0, xlz, u)
        scale_p = 1.0 + 0.45 * u
        if hit:
            scale_p = 1.45 + 0.12 * math.sin(min(1.0, v * 3) * math.pi)
            flash(layer, core, (xlz, cy), lerp(0.6 * s, 1.1 * s, v), 1 - v)
            shake = 6 * k * max(0.0, 1 - v * 3)
        icon(l_kind, xlz, l_color)
        icon(w_kind, xw, w_color, scale=scale_p, occlude=True)

    return shake


def put_text(img, text, org, scale=0.7, color=WHITE, thick=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def center_text(img, text, cx, cy, scale, color=WHITE, thick=2):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    put_text(img, text, (int(cx - tw / 2), int(cy + th / 2)), scale, color, thick)


def rounded_rect(img, box, color, radius=18, thickness=-1, alpha=1.0):
    x1, y1, x2, y2 = map(int, box)
    if alpha < 1.0:
        overlay = img.copy()
        cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
        cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
        cv2.ellipse(overlay, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
        cv2.ellipse(overlay, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
        cv2.ellipse(overlay, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
        cv2.ellipse(overlay, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        return
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)


def draw_score_card(img, cx, cy, label, score, color, k):
    width, height = int(150 * k), int(64 * k)
    x1, y1 = int(cx - width / 2), int(cy - height / 2)
    rounded_rect(img, (x1, y1, x1 + width, y1 + height), GLASS, int(16 * k), -1, 0.78)
    cv2.line(img, (x1 + int(12 * k), y1 + height - 1),
             (x1 + width - int(12 * k), y1 + height - 1), color, max(2, int(3 * k)), cv2.LINE_AA)
    cv2.putText(img, label, (x1 + int(14 * k), y1 + int(24 * k)),
                FONT, 0.52 * k, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(img, str(score), (x1 + int(14 * k), y1 + int(51 * k)),
                FONT, 1.15 * k, color, 2, cv2.LINE_AA)


def draw_bot_avatar(img, cx, cy, bot, k, selected=True):
    radius = int(25 * k)
    color = bot["color"]
    if selected:
        cv2.circle(img, (int(cx), int(cy)), radius + int(5 * k),
                   color, int(2 * k), cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), radius,
               (28, 25, 22), -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), radius - int(7 * k),
               color, int(2 * k), cv2.LINE_AA)
    cv2.ellipse(img, (int(cx), int(cy) + int(7 * k)),
                (int(10 * k), int(13 * k)), 0, 0, 360, color, int(2 * k), cv2.LINE_AA)
    cv2.circle(img, (int(cx) - int(4 * k), int(cy) - int(3 * k)),
               max(1, int(1.5 * k)), (245, 245, 245), -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx) + int(4 * k), int(cy) - int(3 * k)),
               max(1, int(1.5 * k)), (245, 245, 245), -1, cv2.LINE_AA)


def render_campaign_lobby(frame, game, now):
    h, w = frame.shape[:2]
    k = w / 960
    out = frame.copy()

    # Soft color accents frame the lobby while leaving the live camera visible.
    cv2.circle(out, (int(w * 0.12), int(h * 0.28)), int(210 * k), (42, 18, 30), -1, cv2.LINE_AA)
    cv2.circle(out, (int(w * 0.90), int(h * 0.30)), int(230 * k), (30, 25, 48), -1, cv2.LINE_AA)
    out = cv2.addWeighted(frame, 0.82, out, 0.18, 0)

    cv2.putText(out, "GHOST TOWER  /  CAMPAIGN", (int(34 * k), int(42 * k)),
                FONT, 0.62 * k, CYAN, 1, cv2.LINE_AA)
    cv2.line(out, (int(34 * k), int(55 * k)), (int(926 * k), int(55 * k)),
             (90, 75, 58), max(1, int(k)), cv2.LINE_AA)

    panel = (int(35 * k), int(82 * k), int(500 * k), int(453 * k))
    rounded_rect(out, panel, (22, 24, 28), int(22 * k), -1, 0.90)
    cv2.putText(out, "ENTER THE ARENA", (int(65 * k), int(125 * k)),
                FONT, 0.88 * k, WHITE, 2, cv2.LINE_AA)
    cv2.putText(out, "Climb the tower. Beat every ghost.", (int(66 * k), int(154 * k)),
                FONT, 0.48 * k, (190, 195, 205), 1, cv2.LINE_AA)
    cv2.putText(out, "Win 2 rounds to clear a floor.", (int(66 * k), int(177 * k)),
                FONT, 0.48 * k, (190, 195, 205), 1, cv2.LINE_AA)
    cv2.putText(out, f"SHARED GHOST MEMORY  /  {len(game.player_history)} MOVES",
                (int(66 * k), int(197 * k)),
                FONT, 0.36 * k, CYAN, 1, cv2.LINE_AA)

    bot = GHOST_BOTS[game.selected_level - 1]
    card_y = int(205 * k)
    rounded_rect(out, (int(62 * k), card_y, int(473 * k), int(316 * k)),
                 (33, 30, 37), int(18 * k), -1, 0.92)
    draw_bot_avatar(out, 112 * k, 260 * k, bot, 1.15 * k)
    cv2.putText(out, f"FLOOR {game.selected_level:02d}", (int(160 * k), int(237 * k)),
                FONT, 0.42 * k, bot["color"], 1, cv2.LINE_AA)
    cv2.putText(out, bot["name"], (int(160 * k), int(269 * k)),
                FONT, 0.88 * k, WHITE, 2, cv2.LINE_AA)
    cv2.putText(out, bot["title"], (int(160 * k), int(293 * k)),
                FONT, 0.46 * k, bot["color"], 1, cv2.LINE_AA)

    cv2.putText(out, "MATCH FORMAT", (int(68 * k), int(354 * k)),
                FONT, 0.40 * k, CYAN, 1, cv2.LINE_AA)
    cv2.putText(out, "BEST OF 3   /   FIRST TO 2 WINS", (int(68 * k), int(378 * k)),
                FONT, 0.52 * k, WHITE, 1, cv2.LINE_AA)
    if game.match_outcome == "CLEARED":
        message, message_color = "FLOOR CLEARED  -  NEXT FLOOR UNLOCKED", GREEN
    elif game.match_outcome == "RETRY":
        message, message_color = "DEFEATED  -  SELECT THE FLOOR TO RETRY", RED
    else:
        message, message_color = "UP / DOWN  SELECT FLOOR     ENTER  DEPLOY", (195, 195, 195)
    cv2.putText(out, message, (int(68 * k), int(421 * k)),
                FONT, 0.36 * k, message_color, 1, cv2.LINE_AA)

    # The tower is a stack of ten floors. Locked floors remain visible as goals.
    tower_x = int(767.5 * k)
    cv2.rectangle(out, (int(625 * k), int(92 * k)), (int(910 * k), int(446 * k)),
                  (18, 20, 27), -1)
    cv2.rectangle(out, (int(625 * k), int(92 * k)), (int(910 * k), int(446 * k)),
                  (67, 73, 91), max(1, int(k)), cv2.LINE_AA)
    center_text(out, "THE TOWER", 767.5 * k, 79 * k,
                0.48 * k, (215, 220, 235), 1)
    cv2.line(out, (tower_x, int(114 * k)), (tower_x, int(427 * k)),
             (75, 80, 95), max(2, int(4 * k)), cv2.LINE_AA)

    for level in range(10, 0, -1):
        y = int((116 + (10 - level) * 32.5) * k)
        floor_bot = GHOST_BOTS[level - 1]
        unlocked = level <= game.unlocked_level
        selected = level == game.selected_level
        cleared = level <= game.highest_cleared
        color = floor_bot["color"] if unlocked else (75, 78, 88)
        left, right = int(652 * k), int(876 * k)
        if selected:
            rounded_rect(out, (left - int(12 * k), y - int(13 * k),
                               right + int(10 * k), y + int(14 * k)),
                         (45, 43, 52), int(10 * k), -1, 0.95)
        cv2.line(out, (left, y + int(12 * k)), (right, y + int(12 * k)),
                 color, max(2, int((4 if selected else 2) * k)), cv2.LINE_AA)
        cv2.circle(out, (tower_x, y), int((10 if selected else 7) * k),
                   color, -1, cv2.LINE_AA)
        label = "CLEAR" if cleared else ("OPEN" if unlocked else "LOCK")
        cv2.putText(out, f"{level:02d}", (int(665 * k), y + int(4 * k)),
                    FONT, 0.43 * k, color, 1, cv2.LINE_AA)
        cv2.putText(out, floor_bot["name"], (int(700 * k), y + int(4 * k)),
                    FONT, 0.39 * k, color, 1, cv2.LINE_AA)
        cv2.putText(out, label, (int(817 * k), y + int(4 * k)),
                    FONT, 0.30 * k, color, 1, cv2.LINE_AA)

    cv2.putText(out, "T  NORMAL", (int(760 * k), int(493 * k)),
                FONT, 0.43 * k, (190, 195, 205), 1, cv2.LINE_AA)
    cv2.putText(out, "Q  QUIT", (int(865 * k), int(493 * k)),
                FONT, 0.43 * k, (190, 195, 205), 1, cv2.LINE_AA)
    cv2.putText(out, "R  RESET STATS", (int(35 * k), int(493 * k)),
                FONT, 0.43 * k, (190, 195, 205), 1, cv2.LINE_AA)
    return out


def add_glow(base, layer, core):
    h, w = base.shape[:2]
    out = cv2.add(base, layer)
    if layer.any():
        small = cv2.resize(layer, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2), (w, h))
        g2 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (w, h))
        out = cv2.addWeighted(out, 1.0, g1, 1.6, 0)
        out = cv2.addWeighted(out, 1.0, g2, 1.6, 0)
    return cv2.add(out, core)


def render_frame(frame, game, gesture, now, hand_lm=None):
    h, w = frame.shape[:2]
    k = w / 960
    base = cv2.convertScaleAbs(frame, alpha=0.48, beta=-8)

    # Cinematic side and top shading keeps HUD elements readable.
    shade = np.zeros_like(base)
    cv2.rectangle(shade, (0, 0), (w, h), NAVY, -1)
    base = cv2.addWeighted(base, 0.72, shade, 0.28, 0)

    # Subtle arena grid.
    grid = np.zeros_like(base)
    grid_color = (56, 50, 44)
    horizon = int(h * 0.78)
    for x in range(-w, 2 * w, int(72 * k)):
        cv2.line(grid, (x, h), (w // 2 + (x - w // 2) // 3, horizon), grid_color, 1, cv2.LINE_AA)
    for y in range(horizon, h, int(28 * k)):
        cv2.line(grid, (0, y), (w, y), grid_color, 1, cv2.LINE_AA)
    base = cv2.addWeighted(base, 1.0, grid, 0.22, 0)

    if game.tower_mode and game.state == "MENU":
        return render_campaign_lobby(base, game, now)

    layer = np.zeros_like(frame)
    core = np.zeros_like(frame)

    res = game.result if game.state == "RESULT" else None
    t = now - game.t_result if res else 0.0
    shake = 0.0
    if res and res["player"]:
        shake = draw_result(layer, core, res, t, w, h, k)

    out = add_glow(base, layer, core)
    if shake > 0.5:
        dx, dy = shake * math.sin(t * 70), shake * math.cos(t * 55)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        out = cv2.warpAffine(out, M, (w, h))

    if hand_lm is not None and game.state != "RESULT":
        mp_draw.draw_landmarks(out, hand_lm, mp_hands.HAND_CONNECTIONS)

    bot_level = game.ghost_level if game.tower_mode else game.normal_ghost_level
    bot = GHOST_BOTS[bot_level - 1]
    if game.tower_mode:
        draw_score_card(out, w * 0.31, 50 * k, "YOU / SERIES", game.series_player, GREEN, k)
        draw_score_card(out, w * 0.69, 50 * k, bot["name"], game.series_cpu, PINK, k)
        center_text(out, f"FLOOR {game.ghost_level:02d} / FIRST TO 2 / MEMORY {len(game.player_history)}",
                    w / 2, 102 * k, 0.38 * k, bot["color"], 1)
    else:
        draw_score_card(out, w * 0.31, 50 * k, "PLAYER", game.player, GREEN, k)
        opponent_label = "GHOST" if game.ghost_mode else "CPU"
        draw_score_card(out, w * 0.69, 50 * k, opponent_label, game.cpu, PINK, k)
        center_text(out, f"NORMAL MODE / T: TOWER / MEMORY {len(game.player_history)}",
                    w / 2, 102 * k, 0.38 * k, CYAN, 1)
    if game.tower_mode or game.ghost_mode:
        draw_bot_avatar(out, w * 0.80, 50 * k, bot, k)
    rounded_rect(out, (w / 2 - 58 * k, 18 * k, w / 2 + 58 * k, 82 * k),
                 (24, 21, 18), int(18 * k), -1, 0.82)
    cv2.putText(out, "VS", (int(w / 2 - 25 * k), int(64 * k)),
                FONT, 1.0 * k, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(out, f"DRAW {game.draws}", (int(w / 2 - 34 * k), int(h - 16 * k)),
                FONT, 0.48 * k, (180, 180, 180), 1, cv2.LINE_AA)

    if game.state == "WAIT":
        box_y = int(h * 0.83)
        rounded_rect(out, (w * 0.28, box_y, w * 0.72, box_y + int(68 * k)),
                     (28, 24, 20), int(20 * k), -1, 0.88)
        cv2.putText(out, "SHOW YOUR HAND", (int(w * 0.5 - 112 * k), box_y + int(29 * k)),
                    FONT, 0.72 * k, YELLOW, 2, cv2.LINE_AA)
        cv2.putText(out, "or press SPACE", (int(w * 0.5 - 58 * k), box_y + int(54 * k)),
                    FONT, 0.50 * k, (195, 195, 195), 1, cv2.LINE_AA)
        if game.tower_mode:
            center_text(out, f"SERIES  {game.series_player} - {game.series_cpu}",
                        w / 2, h * 0.79, 0.43 * k, bot["color"], 1)
        elif game.ghost_mode:
            center_text(out, "GHOST MODE  /  LEARNING YOUR MOVES",
                        w / 2, h * 0.79, 0.40 * k, bot["color"], 1)
    elif game.state == "COUNT":
        label = game.countdown_label(now)
        if game.ghost_mode and not game.tower_mode:
            cv2.putText(out, "GHOST IS LEARNING...",
                        (int(w * 0.5 - 76 * k), int(h * 0.67)),
                        FONT, 0.42 * k, GHOST_BOTS[game.ghost_level - 1]["color"],
                        1, cv2.LINE_AA)
        if label == "SHOOT!":
            pulse = 1.0 + 0.08 * math.sin(now * 12)
            cv2.circle(out, (int(w / 2), int(h * 0.45)), int(74 * k * pulse), YELLOW, int(5 * k), cv2.LINE_AA)
            center_text(out, label, w / 2, h * 0.45, 1.9 * k, YELLOW, 5)
        else:
            elapsed = now - game.t0
            progress = clamp01((elapsed % STEP) / STEP)
            radius = int((48 + 28 * progress) * k)
            cv2.circle(out, (int(w / 2), int(h * 0.45)), int(92 * k), (55, 48, 38), int(8 * k), cv2.LINE_AA)
            cv2.ellipse(out, (int(w / 2), int(h * 0.45)), (radius, radius),
                        -90, 0, int(360 * (1 - progress)), GREEN, int(5 * k), cv2.LINE_AA)
            center_text(out, label, w / 2, h * 0.45, 4.8 * k, WHITE, 8)
    elif game.state == "RESULT":
        if res["outcome"] == "VOID":
            rounded_rect(out, (w * 0.29, h * 0.38, w * 0.71, h * 0.52),
                         (28, 24, 20), int(18 * k), -1, 0.9)
            center_text(out, "NO CLEAR MOVE", w / 2, h * 0.44, 1.2 * k, YELLOW, 3)
            center_text(out, "Try again", w / 2, h * 0.49, 0.55 * k, (200, 200, 200), 1)
        else:
            ybot = h * 0.52 + 0.34 * h * 0.75
            rounded_rect(out, (w * 0.12, ybot - 28 * k, w * 0.32, ybot + 12 * k),
                         (22, 38, 20), int(14 * k), -1, 0.78)
            rounded_rect(out, (w * 0.68, ybot - 28 * k, w * 0.88, ybot + 12 * k),
                         (38, 20, 22), int(14 * k), -1, 0.78)
            center_text(out, f"YOU  {res['player']}", w * 0.22, ybot - 3 * k, 0.75 * k, GREEN, 2)
            center_text(out, f"CPU  {res['cpu']}", w * 0.78, ybot - 3 * k, 0.75 * k, PINK, 2)
            if t >= T_HIT + 0.2:
                color = {"WIN": GREEN, "LOSE": RED, "DRAW": YELLOW}[res["outcome"]]
                if game.tower_mode and game.series_player >= 2:
                    text = "FLOOR CLEARED!"
                elif game.tower_mode and game.series_cpu >= 2:
                    text = "MATCH LOST"
                elif not game.tower_mode:
                    text = {"WIN": "YOU WIN!", "LOSE": "YOU LOSE", "DRAW": "DRAW"}[res["outcome"]]
                else:
                    text = {"WIN": "ROUND WON", "LOSE": "ROUND LOST", "DRAW": "DRAW"}[res["outcome"]]
                rounded_rect(out, (w * 0.34, h * 0.115, w * 0.66, h * 0.245),
                             (20, 18, 16), int(20 * k), -1, 0.84)
                cv2.rectangle(out, (int(w * 0.38), int(h * 0.237)),
                              (int(w * 0.62), int(h * 0.244)), color, -1)
                center_text(out, text, w / 2, h * 0.19, 1.55 * k, color, 4)

    if game.state != "RESULT":
        shown = gesture if gesture != "NONE" else "..."
        chip_w = int(170 * k)
        rounded_rect(out, (20 * k, h - 58 * k, 20 * k + chip_w, h - 18 * k),
                     (24, 20, 16), int(14 * k), -1, 0.86)
        cv2.putText(out, "MOVE", (int(32 * k), int(h - 42 * k)),
                    FONT, 0.42 * k, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(out, shown, (int(32 * k), int(h - 23 * k)),
                    FONT, 0.68 * k, GREEN, 2, cv2.LINE_AA)

        cv2.putText(out, "T NORMAL" if game.tower_mode else "T TOWER",
                    (int(w - 112 * k), int(h - 42 * k)),
                    FONT, 0.40 * k, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.putText(out, "Q QUIT", (int(w - 112 * k), int(h - 22 * k)),
                    FONT, 0.40 * k, (190, 190, 190), 1, cv2.LINE_AA)
        if not game.tower_mode:
            cv2.putText(out, f"G GHOST: {'ON' if game.ghost_mode else 'OFF'}",
                        (int(w * 0.73), int(h - 42 * k)),
                        FONT, 0.40 * k, CYAN if game.ghost_mode else (190, 190, 190),
                        1, cv2.LINE_AA)
    sound_label = (f"M SOUND {'ON' if game.sound_enabled else 'OFF'}"
                   if winsound is not None else "SOUND N/A")
    cv2.putText(out, sound_label, (int(w * 0.73), int(h - 22 * k)),
                FONT, 0.40 * k, CYAN if game.sound_enabled else (190, 190, 190),
                1, cv2.LINE_AA)
    return out


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    game = Game()
    last_countdown = None
    last_result = None
    impact_result = None
    impact_played = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        gesture = "NONE"
        hand_lm = None
        if result.multi_hand_landmarks:
            hand_lm = result.multi_hand_landmarks[0]
            gesture = hand_move(hand_lm)

        now = time.time()
        game.update(now, gesture, hand_lm is not None)

        if game.sound_enabled and game.state == "COUNT":
            label = game.countdown_label(now)
            if label != last_countdown:
                last_countdown = label
                play_tone(880 if label == "SHOOT!" else 520)
        elif game.state != "COUNT":
            last_countdown = None

        if game.sound_enabled and game.state == "RESULT" and game.result is not last_result:
            last_result = game.result
            if game.result["outcome"] == "WIN":
                play_tone(1046)
            elif game.result["outcome"] == "LOSE":
                play_tone(220)
            elif game.result["outcome"] == "DRAW":
                play_tone(440)
        elif game.state != "RESULT":
            last_result = None

        if game.state == "RESULT":
            if game.result is not impact_result:
                impact_result = game.result
                impact_played = False
            if not impact_played and now - game.t_result >= T_HIT:
                if game.sound_enabled:
                    play_impact_sound(game.result)
                impact_played = True
        else:
            impact_result = None
            impact_played = False

        window_name = "Rock Paper Scissors"
        cv2.imshow(window_name, render_frame(frame, game, gesture, now, hand_lm))

        key = cv2.waitKeyEx(1)
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord('q'):
            break
        elif key in (ord('t'), ord('T')):
            if game.tower_mode:
                game.tower_mode = False
                game.state = "WAIT"
                game.series_player = 0
                game.series_cpu = 0
                game.hold = 0
            else:
                game.tower_mode = True
                game.state = "MENU"
                game.selected_level = min(game.unlocked_level, max(1, game.selected_level))
                game.series_player = 0
                game.series_cpu = 0
                game.match_outcome = None
        elif key == ord(' ') and (game.state == "WAIT" or
                                  (game.tower_mode and game.state == "MENU")):
            game.start(time.time())
        elif key == ord('r'):
            game.reset_scores()
            game.state = "MENU" if game.tower_mode else "WAIT"
            game.selected_level = game.ghost_level
            game.match_outcome = None
        elif key in (ord('m'), ord('M')) and winsound is not None:
            game.sound_enabled = not game.sound_enabled
            if game.sound_enabled:
                play_tone(740, 120)
        elif key in (ord('g'), ord('G')) and not game.tower_mode:
            game.ghost_mode = not game.ghost_mode
        elif key in (13, 10) and game.state == "MENU":
            game.start(time.time())
        elif key in (ord('w'), 2490368) and game.tower_mode and game.state == "MENU":
            game.selected_level = max(1, game.selected_level - 1)
            game.match_outcome = None
        elif key in (ord('s'), 2621440) and game.tower_mode and game.state == "MENU":
            game.selected_level = min(game.unlocked_level, game.selected_level + 1)
            game.match_outcome = None
        elif key == 27 and game.tower_mode and game.state != "MENU":
            game.state = "MENU"
            game.selected_level = game.ghost_level
            game.series_player = 0
            game.series_cpu = 0
            game.hold = 0
            game.match_outcome = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
