"""Top-down renderer for the parking environment.

Draws asphalt, curbs and painted markings, parked cars, and the robot at its real URDF
dimensions: tyres at their actual per-wheel steering angles, chassis, stereo camera and
lidar. It also draws the lidar beams the policy sees, the path driven so far (coloured
by gear), the target pose and a small dashboard.

The static scene is rendered once per layout and cached, so each frame only redraws
the robot.
"""
from __future__ import annotations

import numpy as np

from .geometry import rect_corners
from .kinematics import classify_steering_mode, wheel_commands

ASPHALT = (0.23, 0.24, 0.26)
CONCRETE = (0.72, 0.71, 0.68)
PAINT = (0.93, 0.93, 0.90)
ROBOT_BLUE = (0.15, 0.35, 0.65)  # same colour as the URDF
CAR_COLOURS = [(0.80, 0.16, 0.14), (0.92, 0.92, 0.92), (0.10, 0.10, 0.11), (0.55, 0.57, 0.60),
               (0.16, 0.30, 0.55), (0.85, 0.62, 0.15), (0.22, 0.42, 0.28), (0.45, 0.20, 0.30)]
MODE_STYLE = {
    "counter_phase": ("counter-phase", (0.58, 0.32, 0.85)),
    "in_phase": ("in-phase (crab)", (0.20, 0.70, 0.45)),
    "front_only": ("front steering", (0.60, 0.60, 0.62)),
    "rear_only": ("rear steering", (0.85, 0.55, 0.20)),
    "straight": ("straight", (0.60, 0.60, 0.62)),
}
FWD, REV = (0.25, 0.78, 0.95), (1.00, 0.55, 0.20)
FIG_W, DPI = 10.0, 100


def _view(layout):
    lo, hi = layout.x_limits
    return lo * 0.62, hi * 0.62, -0.22, layout.lane_y[1] + 0.16


def _fig_h(layout) -> float:
    """Figure height that keeps 1:1 metric scale."""
    x0, x1, y0, y1 = _view(layout)
    return round(FIG_W * (y1 - y0) / (x1 - x0) * DPI / 2) * 2 / DPI


def _poly(ax, pts, **kw):
    from matplotlib.patches import Polygon

    ax.add_patch(Polygon(pts, closed=True, **kw))


def _local(x, y, yaw, pts):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.asarray(pts, float)
    return np.c_[x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]]


def _rrect(L, W, r, n=5):
    """Rounded rectangle outline (local frame), corner radius r."""
    r = min(r, L / 2, W / 2)
    pts = []
    for cx, cy, a0 in ((L / 2 - r, W / 2 - r, 0), (-L / 2 + r, W / 2 - r, 90),
                       (-L / 2 + r, -W / 2 + r, 180), (L / 2 - r, -W / 2 + r, 270)):
        for a in np.deg2rad(np.linspace(a0, a0 + 90, n)):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.array(pts)


# ------------------------------------------------------------------ static scene
def _draw_car(ax, b, colour, flip):
    yaw = b.yaw + (np.pi if flip else 0.0)
    L, W = b.length * 0.96, b.width * 0.92
    P = lambda pts: _local(b.x, b.y, yaw, pts)  # noqa: E731
    _poly(ax, P(_rrect(L, W, 0.22 * W) + [0.012, -0.012]), fc="black", alpha=0.35, lw=0)  # shadow
    _poly(ax, P(_rrect(L, W, 0.22 * W)), fc=colour, ec=np.array(colour) * 0.6, lw=0.8)
    glass = (0.13, 0.17, 0.22)
    _poly(ax, P([[0.30 * L, 0.38 * W], [0.14 * L, 0.34 * W], [0.14 * L, -0.34 * W], [0.30 * L, -0.38 * W]]),
          fc=glass, lw=0)  # windscreen
    _poly(ax, P([[-0.27 * L, 0.36 * W], [-0.36 * L, 0.38 * W], [-0.36 * L, -0.38 * W], [-0.27 * L, -0.36 * W]]),
          fc=glass, lw=0)  # rear window
    roof = tuple(min(1.0, 0.12 + 1.05 * c) for c in colour)
    _poly(ax, P(_rrect(0.40 * L, 0.66 * W, 0.08 * W) + [-0.06 * L, 0]), fc=roof, lw=0)
    for sy in (1, -1):
        _poly(ax, P(_rrect(0.05 * L, 0.16 * W, 0.02) + [0.47 * L, sy * 0.33 * W]), fc=(1, 0.95, 0.7), lw=0)
        _poly(ax, P(_rrect(0.04 * L, 0.18 * W, 0.02) + [-0.475 * L, sy * 0.32 * W]), fc=(0.75, 0.05, 0.05), lw=0)
        _poly(ax, P([[0.18 * L, sy * 0.46 * W], [0.14 * L, sy * 0.56 * W], [0.12 * L, sy * 0.46 * W]]),
              fc=np.array(colour) * 0.7, lw=0)  # mirrors


def _render_static(env) -> np.ndarray:
    import matplotlib.pyplot as plt

    lay, p = env.layout, env.p
    x0, x1, y0, y1 = _view(lay)
    fig = plt.figure(figsize=(FIG_W, _fig_h(lay)), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("auto")
    ax.axis("off")

    rng = np.random.default_rng(abs(hash((round(lay.gap, 4), lay.family))) % (2**32))
    noise = rng.normal(0, 1, (int(_fig_h(lay) * DPI) // 6, int(FIG_W * DPI) // 6))
    tex = np.clip(np.array(ASPHALT)[None, None] + 0.018 * noise[..., None], 0, 1)
    ax.imshow(tex, extent=(x0, x1, y0, y1), interpolation="bilinear", zorder=0)

    curb, wall = [o for o in lay.obstacles if o.kind == "curb"], [o for o in lay.obstacles if o.kind == "wall"]
    for o in curb + wall:  # sidewalks beyond curb / wall
        if o.kind == "curb" or abs(o.yaw) < 1e-6 and o.length > 1.0:
            edge = o.y - o.width / 2 if o.kind == "curb" else o.y + o.width / 2
            ys = (y0, edge) if o.kind == "curb" else (edge, y1)
            _poly(ax, [[x0, ys[0]], [x1, ys[0]], [x1, ys[1]], [x0, ys[1]]], fc=CONCRETE, lw=0, zorder=1)
            for x in np.arange(np.floor(x0 / 0.2) * 0.2, x1, 0.2):  # paving joints
                ax.plot([x, x], ys, color=(0.6, 0.6, 0.57), lw=0.6, zorder=1)
        _poly(ax, o.corners(), fc=(0.84, 0.83, 0.80), ec=(0.55, 0.55, 0.52), lw=0.8, zorder=2)

    depth = lay.region[3]
    lane_lo, lane_hi = lay.lane_y
    paint = dict(color=PAINT, lw=1.6, solid_capstyle="butt", zorder=2)
    ax.plot([x0, x1], [depth, depth], **paint)  # edge of the parking strip
    mid = 0.5 * (lane_lo + lane_hi)
    for x in np.arange(x0, x1, 0.24):  # dashed lane centre line
        ax.plot([x, x + 0.12], [mid, mid], color=(0.95, 0.80, 0.25), lw=1.4, zorder=2)

    cars = sorted([o for o in lay.obstacles if o.kind == "car"], key=lambda o: o.x)
    gl, gr = lay.region[0], lay.region[1]
    xs_edges = [gl, gr] + [0.5 * (a.x + b.x) for a, b in zip(cars, cars[1:])
                           if not (a.x < 0 < b.x)]
    for xe in xs_edges:  # bay dividers (lot) / slot ticks (street)
        top = depth if lay.family == "lot" else 0.35 * depth
        ax.plot([xe, xe], [0.0, top], **paint)
    # free slot highlight + painted P
    _poly(ax, [[gl, 0], [gr, 0], [gr, depth], [gl, depth]], fc=(0.2, 0.8, 0.4), alpha=0.10, lw=0, zorder=2)
    ax.text(0.5 * (gl + gr), 0.45 * depth, "P", color=PAINT, alpha=0.35, fontsize=26, weight="bold",
            ha="center", va="center", zorder=2)

    for i, b in enumerate(cars):
        _draw_car(ax, b, CAR_COLOURS[int(rng.integers(len(CAR_COLOURS)))], flip=bool(rng.random() < 0.3))

    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


# ------------------------------------------------------------------ robot
def _draw_robot(ax, env):
    from matplotlib.patches import Circle

    s, p = env.state, env.p
    P = lambda pts: _local(s.x, s.y, s.yaw, pts)  # noqa: E731
    L, T, r, ww = p.wheelbase, p.track, p.wheel_radius, p.wheel_width
    ch_l, ch_w, ch_x = L + 0.06, T - ww - 0.02, (p.lf - p.lr) / 2  # URDF chassis

    _poly(ax, P(_rrect(ch_l + 0.03, T + ww, 0.03) + [ch_x + 0.012, -0.012]), fc="black", alpha=0.35, lw=0, zorder=5)
    angles, _ = wheel_commands(s.v, s.df, s.dr, p)
    for (bx, by), a in zip(p.wheel_positions, angles):  # tyres at their own steering angle
        wx, wy = _local(s.x, s.y, s.yaw, [[bx, by]])[0]
        yaw_w = s.yaw + a
        _poly(ax, _local(wx, wy, yaw_w, _rrect(2 * r, ww, 0.006)), fc=(0.07, 0.07, 0.07), ec="black", lw=0.5, zorder=6)
        for t in np.linspace(-0.75 * r, 0.75 * r, 5):  # tread
            seg = _local(wx, wy, yaw_w, [[t, -0.42 * ww], [t, 0.42 * ww]])
            ax.plot(seg[:, 0], seg[:, 1], color=(0.30, 0.30, 0.30), lw=0.7, zorder=6)
        hub = _local(wx, wy, yaw_w, [[0, -np.sign(by) * 0.5 * ww]])[0]
        ax.add_patch(Circle(hub, 0.008, fc=(0.75, 0.75, 0.78), lw=0, zorder=6))
        # steering knuckle arm
        k = P([[bx, by], [bx, by - np.sign(by) * 0.03]])
        ax.plot(k[:, 0], k[:, 1], color=(0.55, 0.55, 0.58), lw=2.0, zorder=5)

    _poly(ax, P(_rrect(ch_l, ch_w, 0.025) + [ch_x, 0]), fc=ROBOT_BLUE, ec=(0.07, 0.17, 0.35), lw=1.0, zorder=7)
    _poly(ax, P(_rrect(ch_l * 0.78, ch_w * 0.70, 0.015) + [ch_x - 0.01, 0]),
          fc=(0.22, 0.45, 0.78), lw=0, zorder=7)  # top plate
    for sx in (-0.4, 0.4):  # mounting screws
        for sy in (-0.35, 0.35):
            ax.add_patch(Circle(P([[ch_x + sx * ch_l * 0.78, sy * ch_w * 0.7]])[0], 0.004,
                                fc=(0.75, 0.78, 0.85), lw=0, zorder=7))
    cam_x = ch_x + ch_l / 2 - 0.02  # RealSense D455: 124 x 26 mm, 95 mm stereo baseline
    _poly(ax, P(_rrect(0.026, 0.124, 0.008) + [cam_x, 0]), fc=(0.18, 0.18, 0.20), ec=(0.5, 0.5, 0.5), lw=0.6, zorder=8)
    for cy in (0.0475, -0.0475, 0.0):
        ax.add_patch(Circle(P([[cam_x + 0.008, cy]])[0], 0.006 if cy else 0.004,
                            fc=(0.05, 0.05, 0.08) if cy else (0.7, 0.1, 0.1), ec=(0.6, 0.6, 0.65), lw=0.5, zorder=8))
    lid = P([[-ch_x, 0]])[0]
    ax.add_patch(Circle(lid, 0.03, fc=(0.10, 0.10, 0.11), ec=(0.45, 0.45, 0.48), lw=1.0, zorder=8))
    ax.add_patch(Circle(lid, 0.012, fc=(0.25, 0.25, 0.30), lw=0, zorder=8))
    # collision footprint used by the environment
    _poly(ax, rect_corners(s.x, s.y, s.yaw, p.body_length, p.body_width), fill=False,
          ec=(1, 1, 1), lw=0.7, ls=(0, (3, 3)), alpha=0.45, zorder=8)


def _draw_dynamic(ax, env):
    s, p, lay = env.state, env.p, env.layout
    # lidar beams (what the policy sees)
    lid = _local(s.x, s.y, s.yaw, [[-(p.lf - p.lr) / 2, 0]])[0]
    d = env._lidar()
    ang = s.yaw + env.ocfg.beam_angles()
    hit = d < env.ocfg.lidar_range - 1e-6
    for a, r, h in zip(ang, d, hit):
        e = lid + r * np.array([np.cos(a), np.sin(a)])
        ax.plot([lid[0], e[0]], [lid[1], e[1]], color=(1, 0.25, 0.25), lw=0.5, alpha=0.22, zorder=4)
        if h:
            ax.plot(*e, "o", ms=2.2, color=(1, 0.3, 0.3), alpha=0.85, zorder=4)
    # path so far, coloured by gear
    tr = np.array(env._trail) if len(env._trail) > 1 else None
    if tr is not None:
        for i in range(1, len(tr)):
            ax.plot(tr[i - 1:i + 1, 0], tr[i - 1:i + 1, 1], color=FWD if tr[i, 2] >= 0 else REV,
                    lw=2.0, alpha=0.75, solid_capstyle="round", zorder=4)
    # target pose: ghost of the nearest valid goal
    _, best = env._goal_distance()
    gx, gy, gyaw = env._goals[best]
    _poly(ax, rect_corners(gx, gy, gyaw, p.body_length, p.body_width), fill=False,
          ec=(0.35, 1.0, 0.55), lw=1.6, ls=(0, (5, 3)), zorder=4)
    arrow = _local(gx, gy, gyaw, [[0.06, 0], [-0.02, 0.035], [-0.02, -0.035]])
    _poly(ax, arrow, fc=(0.35, 1.0, 0.55), alpha=0.8, lw=0, zorder=4)
    _draw_robot(ax, env)


def _hud(ax, env):
    s = env.state
    t = env._steps * env.cfg.dt
    mode = classify_steering_mode(s.df, s.dr) if abs(s.v) > 1e-3 else "straight"
    name, col = MODE_STYLE.get(mode, (mode, (0.6, 0.6, 0.6)))
    gear = "R" if s.v < -1e-3 else ("D" if s.v > 1e-3 else "-")
    fam = {"street": "parallel street", "lot": "perpendicular lot"}[env.layout.family]
    box = dict(boxstyle="round,pad=0.45", fc=(0.05, 0.06, 0.08), ec=(0.4, 0.4, 0.45), alpha=0.85)
    unit, uname = (env.p.body_length, "length") if env.layout.family == "street" else (env.p.body_width, "width")
    ax.text(0.012, 0.975, f"{fam}   gap {env.layout.gap / unit:.2f}x car {uname}\n"
            f"t {t:4.1f} s    gear {gear}    v {s.v:+.2f} m/s\n"
            f"front {np.rad2deg(s.df):+5.1f} deg   rear {np.rad2deg(s.dr):+5.1f} deg",
            transform=ax.transAxes, va="top", ha="left", family="monospace", fontsize=9.5,
            color="white", bbox=box, zorder=20)
    ax.text(0.988, 0.975, name, transform=ax.transAxes, va="top", ha="right", fontsize=10.5,
            weight="bold", color="white", zorder=20,
            bbox=dict(boxstyle="round,pad=0.45", fc=col, ec="none", alpha=0.95))
    if env._done_reason:
        text, c = {"parked": ("PARKED", (0.15, 0.65, 0.35)), "collision": ("COLLISION", (0.8, 0.15, 0.15)),
                   "timeout": ("TIME OUT", (0.55, 0.55, 0.55))}[env._done_reason]
        ax.text(0.5, 0.80, text, transform=ax.transAxes, ha="center", va="center", fontsize=26,
                weight="bold", color="white", zorder=21,
                bbox=dict(boxstyle="round,pad=0.4", fc=c, ec="white", lw=2, alpha=0.92))


def render_frame(env) -> np.ndarray:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key = id(env.layout)
    if getattr(env, "_static_key", None) != key:
        env._static_img = _render_static(env)
        env._static_key = key
    x0, x1, y0, y1 = _view(env.layout)
    fig = plt.figure(figsize=(FIG_W, _fig_h(env.layout)), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(env._static_img, extent=(x0, x1, y0, y1), zorder=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("auto")
    ax.axis("off")
    _draw_dynamic(ax, env)
    _hud(ax, env)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img
