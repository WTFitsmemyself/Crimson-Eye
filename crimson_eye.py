# crimson_eye.py -- Interactive real-time 3D ASCII eyeball that follows your mouse
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 648, 704
CW, CH = 9, 16
R, C = H // CH, W // CW
EX, EY, ER = W / 2.0, H / 2.0, 360.0

RAMP = np.array([ord(c) for c in " .`:-=+*#%&@"], dtype=np.int32)
SCR = np.array([ord(c) for c in "01#$%&*@!?/\\|<>"], dtype=np.int32)


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def bump(t, t0, w):
    return np.exp(-(((t - t0) / w) ** 2))


def _get_font(ch_size):
    for name in ("DejaVuSansMono-Bold.ttf", "consolab.ttf", "courbd.ttf", "lucon.ttf"):
        try:
            return ImageFont.truetype(name, ch_size - 2)
        except Exception:
            continue
    return ImageFont.load_default()


def _build_lut(cw, ch):
    font = _get_font(ch)
    lut = np.zeros((128, ch, cw), dtype=np.float32)
    for code in range(33, 127):
        im = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(im).text((1, 0), chr(code), fill=255, font=font)
        lut[code] = np.asarray(im, dtype=np.float32) / 255.0
    return lut


def _veins(rng, n=56, size=360):
    im = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(im)
    for _ in range(n):
        ang = rng.uniform(0, 2 * np.pi)
        r = size * 0.5 * rng.uniform(0.92, 1.0)
        x, y = size / 2 + np.cos(ang) * r, size / 2 + np.sin(ang) * r
        hd = ang + np.pi + rng.normal(0, 0.35)
        w = rng.uniform(1.5, 3.0)
        stack = [(x, y, hd, w, rng.integers(16, 34))]
        while stack:
            x, y, hd, w, k = stack.pop()
            for _ in range(int(k)):
                hd += rng.normal(0, 0.28)
                nx, ny = x + np.cos(hd) * 4, y + np.sin(hd) * 4
                d.line([(x, y), (nx, ny)], fill=int(255 * min(1, w / 2.2)), width=max(1, int(w)))
                x, y = nx, ny
                w *= 0.97
                if np.hypot(x - size / 2, y - size / 2) < size * 0.2:
                    break
                if rng.random() < 0.07 and w > 1.0:
                    stack.append((x, y, hd + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0), w * 0.75, k * 0.65))
    return np.asarray(im, np.float32) / 255.0


def setup():
    rng = np.random.default_rng(13)
    veins = _veins(rng)
    lut = _build_lut(CW, CH)

    sy, sx = np.mgrid[0 : R * 2, 0 : C * 2].astype(np.float32)
    px, py = (sx + 0.5) * (CW / 2.0), (sy + 0.5) * (CH / 2.0)

    # Precompute static eyeball sphere geometry
    ux, uy = (px - EX) / ER, (py - EY) / ER
    rr = ux * ux + uy * uy
    inball = rr < 1.0
    nz = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
    scl = 0.98 * (0.55 + 0.45 * (nz ** 0.5))

    hw = ER * 0.86
    xr = np.clip((px - EX) / hw, -1.0, 1.0)
    shape = np.clip(1.0 - xr * xr, 0.0, 1.0) ** 0.85
    in_hw = np.abs(px - EX) < hw

    # Skin base textures
    n1 = rng.random((R * 2 // 6 + 2, C * 2 // 6 + 2)).astype(np.float32)
    big = np.asarray(Image.fromarray((n1 * 255).astype(np.uint8)).resize((C * 2, R * 2), Image.BILINEAR), np.float32) / 255.0
    pores = rng.random((R * 2, C * 2)).astype(np.float32)
    crease = np.zeros((R * 2, C * 2), np.float32)
    for k in range(9):
        up = k < 5
        off = (0.62 + 0.11 * k) if up else (0.6 + 0.12 * (k - 5))
        yy_ = EY + (-1 if up else 1) * ER * off * (1.0 - ((px - EX) / (ER * 1.05)) ** 2 * 0.35)
        crease += np.exp(-(((py - yy_) / 4.5) ** 2)) * (0.6 + 0.4 * np.sin(px * 0.02 + k))

    # Cracks
    im = Image.new("L", (C * 2, R * 2), 0)
    d = ImageDraw.Draw(im)
    for _ in range(22):
        x, y = rng.uniform(0, C * 2), rng.uniform(0, R * 2)
        hd = rng.uniform(0, 2 * np.pi)
        w = rng.uniform(1.0, 2.5)
        for _ in range(int(rng.integers(15, 45))):
            hd += rng.normal(0, 0.55)
            nx, ny = x + np.cos(hd) * 3, y + np.sin(hd) * 3
            d.line([(x, y), (nx, ny)], fill=255, width=max(1, int(w)))
            x, y = nx, ny
            if rng.random() < 0.06:
                hd += rng.choice([-1, 1]) * 1.2
    cracks = np.asarray(im, np.float32) / 255.0

    # Under-skin veins
    im = Image.new("L", (C * 2, R * 2), 0)
    d = ImageDraw.Draw(im)
    for _ in range(26):
        ang = rng.uniform(0, 2 * np.pi)
        x, y = (EX + np.cos(ang) * ER * 0.95) / (CW / 2.0), (EY + np.sin(ang) * ER * 0.95) / (CH / 2.0)
        hd = ang + rng.normal(0, 0.3)
        for _ in range(int(rng.integers(20, 45))):
            hd += rng.normal(0, 0.25)
            nx, ny = x + np.cos(hd) * 4, y + np.sin(hd) * 4
            d.line([(x, y), (nx, ny)], fill=255, width=2)
            x, y = nx, ny
    sveins = np.asarray(im, np.float32) / 255.0

    # Precompute static skin darkening
    skin_base = (0.5 + 0.25 * big + 0.12 * (pores > 0.86) - 0.18 * crease)
    skin_base *= np.clip(1.35 - np.hypot((px - EX) / 540.0, (py - EY) / 460.0), 0.35, 1.0)
    skin_base = skin_base * (1.0 - 0.95 * cracks) * (1.0 - 0.5 * sveins) * 0.5

    # Static lash x-offsets
    lash_xk = EX - hw * 0.92 + np.arange(38) * (hw * 1.84 / 37.0)
    lash_sk = np.clip(1.0 - ((lash_xk - EX) / hw) ** 2, 0.0, 1.0) ** 0.85
    lash_dirx = (lash_xk - EX) / hw * 0.8

    return dict(
        lut=lut, veins=veins, px=px, py=py, ux=ux, uy=uy, inball=inball, nz=nz,
        scl=scl, grain=0.78 + 0.22 * pores, hw=hw, shape=shape, in_hw=in_hw,
        skin_base=skin_base, sveins=sveins,
        lash_xk=lash_xk, lash_sk=lash_sk, lash_dirx=lash_dirx,
        ph=rng.random((R, C)).astype(np.float32),
        rnd=rng.random((64, R)).astype(np.float32),
        gx=EX, gy=EY,
    )


def render_live(t, mx, my, speed, clicks, s):
    px, py = s["px"], s["py"]

    # Smooth gaze lag toward real mouse position
    s["gx"] += (mx - s["gx"]) * 0.28
    s["gy"] += (my - s["gy"]) * 0.28
    yaw = float(np.clip(np.arctan2(s["gx"] - EX, 540.0) * 1.25, -0.62, 0.62))
    pitch = float(np.clip(np.arctan2(s["gy"] - EY, 540.0) * 1.25, -0.48, 0.48))
    yaw += 0.012 * np.sin(t * 37.0) * np.sin(t * 3.1)

    # Periodic heartbeat + blink + click flinch
    beat_phase = (t % 0.85)
    pu = float(min(np.exp(-((beat_phase - 0.1) / 0.06) ** 2) + 0.6 * np.exp(-((beat_phase - 0.26) / 0.05) ** 2), 1.2))
    blink_t = t % 4.3
    op = 1.0 - 0.97 * np.exp(-((blink_t - 4.0) / 0.06) ** 2)
    for tc in clicks:
        op *= 1.0 - 0.78 * np.exp(-((t - (tc + 0.04)) / 0.05) ** 2)
    op = float(np.clip(op, 0.0, 1.15))

    # Pupil reacts to mouse proximity, speed, and clicks
    d_mouse = np.hypot(mx - EX, my - EY) / ER
    near = np.clip(1.25 - d_mouse, 0.0, 1.0)
    pr = 0.36 + 0.08 * np.sin(t * 0.9) - 0.15 * near + 0.05 * pu
    pr += 0.12 * float(np.clip((speed - 200.0) / 1500.0, 0.0, 1.0))
    for tc in clicks:
        pr += 0.22 * np.exp(-((t - (tc + 0.2)) / 0.22) ** 2)
    pr = float(np.clip(pr, 0.22, 0.92))

    # Rotate eyeball normal
    cyw, syw, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    ux, uy, nz = s["ux"], s["uy"], s["nz"]
    x1 = ux * cyw - nz * syw
    z1 = ux * syw + nz * cyw
    y2 = uy * cp - z1 * sp
    z2 = uy * sp + z1 * cp
    th = np.arccos(np.clip(z2, -1.0, 1.0))
    phi = np.arctan2(y2, x1)

    IRIS, LIMB = 0.4, 0.05
    pup = pr * IRIS
    tw_ = (0.25 * np.sin(t * 1.7) + 0.9 * (pr - 0.36)) * np.clip(1.0 - th / IRIS, 0.0, 1.0)
    fib = 0.5 + 0.5 * np.sin((phi + tw_) * 70.0 + 3.0 * np.sin(phi * 9.0) + th * 8.0 - pr * 6.0)
    q = np.clip((th - pup) / (IRIS - pup), 0.0, 1.0)
    iris_l = (0.38 + 0.62 * fib) * (0.65 + 0.5 * np.exp(-(((q - 0.35) / 0.25) ** 2)))
    iris_l *= 1.0 - 0.75 * sm((th - (IRIS - LIMB)) / LIMB)
    iris_red = 0.7 + 0.3 * fib

    vmap = s["veins"]
    n_ = vmap.shape[0]
    sth = np.sin(th)
    vu = np.clip((sth * np.cos(phi) * 0.5 + 0.5) * (n_ - 1), 0, n_ - 1).astype(np.int32)
    vv = np.clip((sth * np.sin(phi) * 0.5 + 0.5) * (n_ - 1), 0, n_ - 1).astype(np.int32)
    vein = vmap[vv, vu] * sm((th - 0.46) / 0.35) * (0.6 + 0.55 * pu)

    pr_ = np.sin(pup)
    wob = 1.0 + 0.07 * np.sin(phi * 5.0 + t * 6.3) + 0.045 * np.sin(phi * 9.0 - t * 9.1)
    rn = (sth / pr_) / wob
    inpup = rn < 1.0

    lum = np.where(inpup, 0.0, np.where(th < IRIS, iris_l, s["scl"] * s["grain"] * (1.0 - 0.45 * vein)))
    red = np.where(inpup, 0.0, np.where(th < IRIS, iris_red, np.clip(vein * 1.8 + 0.08, 0.0, 1.0)))
    rim = np.exp(-(((rn - 1.16) / 0.16) ** 2)) * (th < IRIS) * (0.7 + 0.5 * pu)
    lum = np.where(inpup, lum, np.clip(lum + 0.95 * rim, 0.0, 1.0))
    red = np.where(inpup, red, np.clip(red + 0.95 * rim, 0.0, 1.0))

    # Wet highlights + mouse reflection on the cornea
    hl = np.exp(-(((px - (EX - 72)) / 20.0) ** 2 + ((py - (EY - 56)) / 16.0) ** 2))
    hl += 0.75 * np.exp(-(((px - (EX + (mx - EX) * 0.18)) / 7.0) ** 2 + ((py - (EY + (my - EY) * 0.18)) / 7.0) ** 2))
    lum = np.clip(lum + hl * 0.95, 0.0, 1.0)
    red = red * (1.0 - np.clip(hl, 0.0, 1.0))

    # Eyelids
    up_y = EY - ER * 0.5 * s["shape"] * (0.06 + 0.94 * op) - 4
    lo_y = np.maximum(EY + ER * 0.36 * s["shape"] * (0.2 + 0.8 * op) + 3, up_y + 1)
    opening = (py > up_y) & (py < lo_y) & s["in_hw"]
    shadow = np.clip(1.0 - (py - up_y) / 65.0, 0.0, 1.0) ** 1.6
    lum *= 1.0 - 0.75 * shadow

    dist_lid = np.minimum(np.abs(py - up_y), np.abs(py - lo_y))
    skin = s["skin_base"] * np.clip(0.45 + dist_lid / 90.0, 0.0, 1.0)
    skin_red = np.clip(0.35 + 0.4 * np.exp(-dist_lid / 26.0) + s["sveins"] * (0.5 + 0.5 * pu), 0.0, 1.0)

    L = np.where(opening & s["inball"], lum, skin)
    Rd = np.where(opening & s["inball"], red, skin_red)
    rim_lid = (np.abs(py - up_y) < 3.5) | (np.abs(py - lo_y) < 3.0)
    L = np.where(rim_lid & s["in_hw"], 0.06, L)

    # Downsample 2x2 samples to cell grid
    Lc = np.clip(L.reshape(R, 2, C, 2).mean((1, 3)), 0.0, 1.0) ** 0.85
    Rc = np.clip(Rd.reshape(R, 2, C, 2).mean((1, 3)), 0.0, 1.0)

    G = np.where(Lc > 0.06, RAMP[np.clip((Lc * len(RAMP)).astype(np.int32), 0, len(RAMP) - 1)], 32)
    k = Rc[..., None]
    crimson = np.array([1.0, 0.07, 0.12], dtype=np.float32)
    bone = np.array([0.97, 0.94, 0.88], dtype=np.float32)
    col = (bone * (1.0 - k) + crimson * k) * np.clip(0.45 + 0.9 * Lc, 0.0, 1.0)[..., None]

    # Brief glitch on click
    g = 0.0
    for tc in clicks:
        g = max(g, 0.85 * float(np.exp(-((t - (tc + 0.05)) / 0.09) ** 2)))
    if g > 0.05:
        rnd = s["rnd"][int(t * 23) % 64]
        band = rnd > 1.0 - 0.35 * g
        shift = ((rnd * 97).astype(np.int32) % 15 - 7) * band * (1.0 + 2.0 * g)
        for r in range(R):
            sh = int(shift[r])
            if sh:
                G[r] = np.roll(G[r], sh)
                col[r] = np.roll(col[r], sh, axis=0)
        scr = (s["ph"] > 1.0 - 0.25 * g) & band[:, None]
        G = np.where(scr, SCR[((s["ph"] * 91 + t * 30).astype(np.int32)) % len(SCR)], G)

    # Stamp glyphs cleanly onto uint8 canvas
    glyphs = s["lut"][G].transpose(0, 2, 1, 3).reshape(R * CH, C * CW)
    rgb = np.repeat(np.repeat(col * 255.0, CH, axis=0), CW, axis=1)
    canvas = np.clip(glyphs[..., None] * rgb, 0, 255).astype(np.uint8)
    return canvas


if __name__ == "__main__":
    import tkinter as tk
    from PIL import ImageTk

    s = setup()
    root = tk.Tk()
    root.title("Crimson Eye — Move mouse & click")
    root.configure(bg="black")
    lbl = tk.Label(root, bg="black", cursor="crosshair")
    lbl.pack()

    state = {"mx": EX, "my": EY, "prev_mx": EX, "prev_my": EY, "prev_t": time.perf_counter(), "speed": 0.0, "clicks": []}

    def on_move(e):
        now = time.perf_counter()
        dt = max(now - state["prev_t"], 1e-3)
        state["speed"] = np.hypot(e.x - state["prev_mx"], e.y - state["prev_my"]) / dt
        state["mx"], state["my"] = float(e.x), float(e.y)
        state["prev_mx"], state["prev_my"], state["prev_t"] = float(e.x), float(e.y), now

    def on_click(e):
        t_now = time.perf_counter() - t0
        state["clicks"] = [c for c in state["clicks"] if t_now - c < 1.5] + [t_now]

    lbl.bind("<Motion>", on_move)
    lbl.bind("<Button-1>", on_click)

    t0 = time.perf_counter()

    def tick():
        t_now = time.perf_counter() - t0
        state["speed"] *= 0.85
        frame = render_live(t_now, state["mx"], state["my"], state["speed"], state["clicks"], s)
        tk_img = ImageTk.PhotoImage(Image.fromarray(frame))
        lbl.configure(image=tk_img)
        lbl.image = tk_img
        root.after(16, tick)

    tick()
    root.mainloop()