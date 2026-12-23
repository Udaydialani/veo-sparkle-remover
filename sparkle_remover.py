#!/usr/bin/env python
"""Find and remove the VISIBLE Gemini/Veo sparkle, moving or zoomed, at any video size. Runs locally.

usage:  python sparkle_remover.py input.mp4 [-o out.mp4] [--cpu] [--detect-only] [--full-frame]

1. Shape-match the sparkle in every frame at many sizes.
2. Link matches into tracks inside each shot, so weak frames are filled from their neighbours.
3. Fill the tracked sparkle with LaMa (OpenCV inpaint if LaMa is missing).
4. Scan the output again and report frames that still look suspicious.
The input is never overwritten. Audio is copied. SynthID / invisible marks are NOT touched.
"""
import argparse, json, os, subprocess, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
STRONG, WEAK, MEAN_OK = 0.60, 0.30, 0.41
MODEL_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


class Lama:
    """The big-lama inpainting model (TorchScript). Downloaded once, then works offline."""

    def __init__(self, cpu):
        import torch
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
        path = os.environ.get("LAMA_MODEL") or os.path.join(torch.hub.get_dir(), "checkpoints", "big-lama.pt")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print("downloading the fill model once (about 200 MB) ...", flush=True)
            torch.hub.download_url_to_file(MODEL_URL, path + ".part")
            os.replace(path + ".part", path)
        self.model = torch.jit.load(path, map_location=self.device).eval()

    def __call__(self, rgb, mask):
        t = self.torch
        img = t.from_numpy(rgb.astype(np.float32).transpose(2, 0, 1) / 255.0)[None].to(self.device)
        m = t.from_numpy((mask > 0).astype(np.float32))[None, None].to(self.device)
        with t.inference_mode():
            out = self.model(img, m)[0].permute(1, 2, 0).cpu().numpy()
        return np.clip(out * 255, 0, 255).astype(np.uint8)


def probe(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,r_frame_rate", "-of", "json", path])
    s = json.loads(out)["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return s["width"], s["height"], float(n) / float(d), s["r_frame_rate"]


def frames(path, W, H):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=10**8)
    try:
        while True:
            b = p.stdout.read(W * H * 3)
            if len(b) < W * H * 3:
                break
            yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    finally:
        p.stdout.close(); p.wait()


def shape():
    S = np.load(os.path.join(HERE, "assets", "sparkle.npz"))["S"].astype(np.float32)
    ys, xs = np.where(S > 0.03)
    return S[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def highpass(g, sigma):
    h = g - cv2.GaussianBlur(g, (0, 0), sigma)
    return np.tanh(h / 30.0).astype(np.float32) * 30.0      # stops hard edges from dominating


class Finder:
    def __init__(self, T, base, W, H, full):
        self.T, self.base = T, base
        self.x0, self.y0 = (0, 0) if full else (int(W * 0.55), int(H * 0.70))
        self.sigma = 14 * base
        self.coarse = [self._tpl(s * base * 0.5, 1.0) for s in (0.7, 0.8, 0.9, 1.0, 1.12, 1.26, 1.42, 1.6)]
        self._cache = {}

    def _tpl(self, sx, asp):
        t = cv2.resize(self.T, None, fx=max(sx, 0.05), fy=max(sx * asp, 0.05), interpolation=cv2.INTER_AREA)
        m = max(3, int(t.shape[1] * 0.15))
        t = np.pad(t, m) * 160.0
        return highpass(t, self.sigma * sx / self.base), sx, sx * asp

    def fine(self, s, asp):
        k = (round(s, 2), asp)
        if k not in self._cache:
            self._cache[k] = self._tpl(k[0], asp)
        return self._cache[k]

    def region(self, bgr):
        g = cv2.cvtColor(bgr[self.y0:, self.x0:], cv2.COLOR_BGR2GRAY)
        m = int(90 * self.base)                     # lets a sparkle that slides off the edge still match
        return cv2.copyMakeBorder(g, 0, m, 0, m, cv2.BORDER_REPLICATE)

    def find(self, gray, top=3):
        g = gray.astype(np.float32)
        hp = highpass(g, self.sigma)
        small = highpass(cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), self.sigma * 0.5)
        cand = []
        for t, sx, sy in self.coarse:
            if t.shape[0] >= small.shape[0] or t.shape[1] >= small.shape[1]:
                continue
            r = np.nan_to_num(cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED), posinf=0, neginf=0)
            for _ in range(top):
                _, v, _, (x, y) = cv2.minMaxLoc(r)
                cand.append((v, (x + t.shape[1] / 2) * 2, (y + t.shape[0] / 2) * 2, sx * 2))
                h, w = t.shape
                r[max(0, y - h // 2):y + h // 2, max(0, x - w // 2):x + w // 2] = 0
        cand.sort(reverse=True)
        picked = []
        for v, cx, cy, s in cand:
            if all(abs(cx - p[1]) + abs(cy - p[2]) > 40 * self.base for p in picked):
                picked.append((v, cx, cy, s))
            if len(picked) == top:
                break
        out = []
        for _, cx, cy, s in picked:
            best = (-1.0, cx, cy, s, s)
            for ds in (0.92, 0.96, 1.0, 1.04, 1.08):
                for asp in (1.0, 1.12, 0.9):
                    t, sx, sy = self.fine(s * ds, asp)
                    h, w = t.shape
                    m = int(8 * self.base) + 2
                    ax, ay = max(0, int(cx - w / 2) - m), max(0, int(cy - h / 2) - m)
                    win = hp[ay:ay + h + 2 * m, ax:ax + w + 2 * m]
                    if win.shape[0] < h or win.shape[1] < w:
                        continue
                    _, v, _, (x, y) = cv2.minMaxLoc(np.nan_to_num(
                        cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED), posinf=0, neginf=0))
                    if v > best[0]:
                        best = (v, ax + x + w / 2, ay + y + h / 2, sx, sy)
            if best[0] >= WEAK:
                out.append([float(best[0]), best[1] + self.x0, best[2] + self.y0, float(best[3]), float(best[4])])
        return out


def default_home(W, H, base):
    return W - 180 * base, H - 179 * base           # where Veo normally puts the sparkle


def patch_of(gray, W, H, base):
    """Fixed window around the usual position, high-passed; averaged per shot later."""
    cx, cy = default_home(W, H, base)
    r = int(130 * base)
    p = gray[int(cy) - r:int(cy) + r, int(cx) - r:int(cx) + r].astype(np.float32)
    return highpass(p, 14 * base).astype(np.float16)


def match_mean(finder, mean, cx, cy, W, H):
    """Best (score, cx, cy, sx, sy) near (cx, cy) on a shot-averaged patch."""
    base = finder.base
    hx, hy = default_home(W, H, base)
    r = int(130 * base)
    ox, oy, m = int(hx) - r, int(hy) - r, int(14 * base) + 2
    best = (-1.0, cx, cy, base, base)
    for s in (0.86, 0.9, 0.95, 1.0, 1.05, 1.1, 1.16):
        for asp in (1.0, 1.12, 0.9):
            t, sx, sy = finder.fine(s * base, asp)
            h, w = t.shape
            x, y = max(0, int(cx - ox - w / 2) - m), max(0, int(cy - oy - h / 2) - m)
            win = mean[y:y + h + 2 * m, x:x + w + 2 * m]
            if win.shape[0] < h or win.shape[1] < w:
                continue
            _, v, _, (px, py) = cv2.minMaxLoc(np.nan_to_num(
                cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED), posinf=0, neginf=0))
            if v > best[0]:
                best = (float(v), ox + x + px + w / 2, oy + y + py + h / 2, sx, sy)
    return best


def poster_fade(thumbs):
    """Return (start, end) of a dissolve into a closing card, or None."""
    n = len(thumbs)
    d = np.array([np.abs(t - thumbs[-1]).mean() for t in thumbs])
    drop = -np.diff(d)
    fast = drop > 3.0
    runs, i = [], int(n * 0.5)
    while i < n - 1:
        if fast[i]:
            j = i
            while j < n - 1 and fast[j]:
                j += 1
            if j - i >= 4 and d[i] - d[j] > 25:
                runs.append((i, j))
            i = j
        i += 1
    if not runs:
        return None
    a, b = runs[-1]
    return max(0, a - 2), min(n, b + 2)


def shots(thumbs, stop):
    cuts = [0] + [i for i in range(1, stop) if np.abs(thumbs[i] - thumbs[i - 1]).mean() > 28] + [stop]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def build_tracks(dets, shot_list, finder, patches, W, H):
    """Per frame: list of (cx, cy, sx, sy) to fill."""
    base = finder.base
    plan = [[] for _ in dets]
    near = 30 * base
    home_pts = [(d[1], d[2], d[3], d[4]) for ds in dets for d in ds[:1] if d[0] >= 0.75]
    home = np.median(np.array(home_pts), 0) if len(home_pts) >= 8 else None
    for a, b in shot_list:
        tracks = []
        for i in range(a, b):
            for d in dets[i]:
                for t in tracks:
                    j, e = t[-1]
                    if 0 < i - j <= 24 and abs(d[1] - e[1]) + abs(d[2] - e[2]) <= near and abs(d[3] / e[3] - 1) < 0.2:
                        t.append((i, d))
                        break
                else:
                    tracks.append([(i, d)])
        good = []
        for t in tracks:
            strong = [(i, d) for i, d in t if d[0] >= STRONG]
            if len(strong) >= min(5, max(2, (b - a) // 3)):
                good.append(strong)
        good.sort(key=len, reverse=True)
        covered = []
        for strong in good:
            fi = np.array([i for i, _ in strong])
            v = np.array([d[1:] for _, d in strong])
            static = np.all(np.percentile(v[:, :2], 90, 0) - np.percentile(v[:, :2], 10, 0) < 5 * base)
            if static:
                vals = np.repeat(np.median(v, 0)[None], b - a, 0)
                lo, hi = a, b
            else:
                sm = np.array([np.median(v[max(0, k - 3):k + 4], 0) for k in range(len(v))])
                vals = np.stack([np.interp(np.arange(a, b), fi, sm[:, c]) for c in range(4)], 1)
                for end, pts in ((fi[0], slice(0, 7)), (fi[-1], slice(-7, None))):
                    if len(fi[pts]) >= 4:                    # keep moving past the last clear match
                        vel = np.polyfit(fi[pts], v[pts, :2], 1)[0]
                        out_f = np.arange(a, b) < end if end == fi[0] else np.arange(a, b) > end
                        step = (np.arange(a, b)[out_f] - end)[:, None]
                        vals[out_f, :2] += vel * step
                lo, hi = max(a, fi[0] - 6), min(b, fi[-1] + 7)
            for i in range(lo, hi):
                c = vals[i - a]
                if all(abs(c[0] - p[0]) + abs(c[1] - p[1]) > 20 * base for p in plan[i]):
                    plan[i].append(tuple(float(x) for x in c))
            covered.append(np.median(v, 0))
        # weak but stationary sparkle: average the whole shot, then look at the usual position
        usual = (home[0], home[1]) if home is not None else default_home(W, H, base)
        if not any(abs(c[0] - usual[0]) + abs(c[1] - usual[1]) < near for c in covered):
            mean = np.mean(np.stack(patches[a:b]).astype(np.float32), axis=0).astype(np.float32)
            v, cx, cy, sx, sy = match_mean(finder, mean, usual[0], usual[1], W, H)
            if v >= MEAN_OK and b - a >= 8:
                for i in range(a, b):
                    plan[i].append((float(cx), float(cy), float(sx), float(sy)))
    return plan


class Filler:
    def __init__(self, T, W, H, base, cpu, no_lama, best=False):
        self.factor, self.minside, self.scale = (2.2, 384, 1.0) if best else (1.5, 256, 0.65)
        self.cache, self.reused = {}, 0
        self.T, self.W, self.H, self.base = T, W, H, base
        self.lama = None
        if not no_lama:
            try:
                self.lama = Lama(cpu)
                print("fill: LaMa on", self.lama.device)
            except Exception as e:  # noqa
                print("fill: LaMa unavailable, using OpenCV (lower quality):", str(e)[:200])

    def mask(self, items):
        m = np.zeros((self.H, self.W), np.uint8)
        for cx, cy, sx, sy in items:
            t = cv2.resize(self.T, None, fx=sx, fy=sy)
            h, w = t.shape
            x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
            ax, ay, bx, by = max(0, x), max(0, y), min(self.W, x + w), min(self.H, y + h)
            if bx > ax and by > ay:
                m[ay:by, ax:bx] |= (t[ay - y:by - y, ax - x:bx - x] > 0.03).astype(np.uint8)
        k = 2 * int(round(10 * self.base)) + 1
        return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    def cached(self, cx, cy, side, crop, cm):
        """Still shot: if the surroundings have not changed, reuse the last fill (faster, no flicker)."""
        hit = self.cache.get((cx, cy, side))
        if hit is None or not np.array_equal(hit[1], cm):
            return None
        ring = (cv2.dilate(cm, np.ones((int(40 * self.base) | 1,) * 2, np.uint8)) > 0) & (cm == 0)
        if np.abs(crop.astype(np.int16) - hit[0])[ring].mean() > 1.5:
            return None
        self.reused += 1
        return hit[2]

    def inpaint(self, crop, cm, side):
        if self.lama is None:
            return cv2.inpaint(np.ascontiguousarray(crop), cm * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
        n = (int(side * self.scale) + 7) // 8 * 8
        img = cv2.resize(np.ascontiguousarray(crop[..., ::-1]), (n, n), interpolation=cv2.INTER_AREA)
        k = cv2.resize(cm, (n, n), interpolation=cv2.INTER_NEAREST) * 255
        res = self.lama(img, k)[:n, :n, ::-1]
        return cv2.resize(res, (side, side), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    def fill(self, bgr, m):
        ys, xs = np.where(m)
        if not len(xs):
            return bgr
        side = max(int(self.minside * self.base), int(max(xs.max() - xs.min(), ys.max() - ys.min()) * self.factor))
        side = (side + 7) // 8 * 8
        pad = side
        cx, cy = int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2)
        img = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        mm = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0 = cx + pad - side // 2, cy + pad - side // 2
        crop = img[y0:y0 + side, x0:x0 + side]
        cm = mm[y0:y0 + side, x0:x0 + side]
        res = self.cached(cx, cy, side, crop, cm)
        if res is None:
            res = self.inpaint(crop, cm, side)
            self.cache[(cx, cy, side)] = (crop.astype(np.int16), cm.copy(), res)
        z = np.clip(cv2.GaussianBlur(cm.astype(np.float32), (0, 0), 2.5 * self.base) * 1.3, 0, 1)[..., None]
        img[y0:y0 + side, x0:x0 + side] = np.clip(crop + (res - crop) * z + 0.5, 0, 255).astype(np.uint8)
        return img[pad:pad + self.H, pad:pad + self.W]


def unfade(O, V, P0, m, base):
    """Dissolve frame = a*poster + b*clean video + c; rebuild only the sparkle area from that fit."""
    H, W = m.shape
    ring = (cv2.dilate(m, np.ones((int(120 * base) | 1,) * 2, np.uint8)) > 0) & (m == 0)
    O, V = O.astype(np.float32), V.astype(np.float32)
    best = None
    for sc in np.arange(0.975, 1.0251, 0.0025):
        for dy in range(-16, 17, 2):
            M = np.float32([[sc, 0, (1 - sc) * W / 2], [0, sc, (1 - sc) * H / 2 + dy * base]])
            P = cv2.warpAffine(P0, M, (W, H), borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            A = np.stack([P[..., 1][ring], V[..., 1][ring], np.ones(ring.sum())], 1)
            co = np.linalg.lstsq(A, O[..., 1][ring], rcond=None)[0]
            e = np.sqrt(np.mean((A @ co - O[..., 1][ring]) ** 2))
            if best is None or e < best[0]:
                best = (e, P)
    e, P = best
    est = np.zeros_like(O)
    for c in range(3):
        A = np.stack([P[..., c][ring], V[..., c][ring], np.ones(ring.sum())], 1)
        co = np.linalg.lstsq(A, O[..., c][ring], rcond=None)[0]
        est[..., c] = co[0] * P[..., c] + co[1] * V[..., c] + co[2]
    z = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.5 * base) * 1.3, 0, 1)[..., None]
    return np.clip(O + (est - O) * z + 0.5, 0, 255).astype(np.uint8), float(e)


def scan(path, W, H, finder):
    dets, thumbs, patches = [], [], []
    workers = max(1, (os.cpu_count() or 2) // 2)
    cv2.setNumThreads(1)                      # one thread per frame worker
    pool, queue = ThreadPoolExecutor(workers), deque()
    for i, f in enumerate(frames(path, W, H)):
        queue.append(pool.submit(finder.find, finder.region(f)))
        if len(queue) > 2 * workers:
            dets.append(queue.popleft().result())
        patches.append(patch_of(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), W, H, finder.base))
        thumbs.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (108, 192),
                                 interpolation=cv2.INTER_AREA).astype(np.float32))
        if i % 100 == 0:
            print("  scanned", i, flush=True)
    dets.extend(q.result() for q in queue)
    pool.shutdown()
    cv2.setNumThreads(-1)
    return dets, thumbs, patches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU")
    ap.add_argument("--best", action="store_true", help="larger, full-resolution fill (about 4-5x slower)")
    ap.add_argument("--no-lama", action="store_true", help="OpenCV fill only (no PyTorch)")
    ap.add_argument("--full-frame", action="store_true", help="search everywhere, not only bottom-right")
    ap.add_argument("--detect-only", action="store_true", help="write the report, not a video")
    ap.add_argument("--report", help="JSON report path (default: next to the output)")
    a = ap.parse_args()
    t0 = time.time()
    src = os.path.abspath(a.input)
    out = os.path.abspath(a.output or os.path.splitext(src)[0] + "_clean.mp4")
    if os.path.normcase(out) == os.path.normcase(src):
        sys.exit("Output must differ from input.")
    W, H, fps, rate = probe(src)
    base = min(W, H) / 1080.0
    T = shape()
    finder = Finder(T, base, W, H, a.full_frame)
    dets, thumbs, patches = scan(src, W, H, finder)
    n = len(dets)
    fade = poster_fade(thumbs)
    stop = fade[0] if fade else n
    plan = build_tracks(dets[:stop], shots(thumbs, stop), finder, patches, W, H) + [[] for _ in range(n - stop)]
    hit = sum(1 for p in plan if p)
    print(f"{n} frames, sparkle tracked in {hit}; end-card fade: {fade}")
    report = {"frames": n, "size": [W, H], "fade": fade, "plan": plan, "detections": dets,
              "scores": [[d[0] for d in x] for x in dets]}
    rp = a.report or os.path.splitext(out)[0] + "_report.json"
    if a.detect_only or not hit:
        json.dump(report, open(rp, "w"))
        print("report:", rp, "" if hit else "(no sparkle found, no video written)")
        return

    filler = Filler(T, W, H, base, a.cpu, a.no_lama, a.best)
    poster = None
    if fade:
        for i, f in enumerate(frames(src, W, H)):
            if i == min(n - 1, fade[1]):
                poster = f.copy()
                break
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", rate, "-i", "-", "-i", src, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy",
                            "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    last_clean, last_items = None, []
    for i, f in enumerate(frames(src, W, H)):
        if plan[i]:
            res = filler.fill(f, filler.mask(plan[i]))
            last_clean, last_items = res, plan[i]
        elif fade and fade[0] <= i < fade[1] and last_clean is not None:
            res, _ = unfade(f, last_clean, poster, filler.mask(last_items), base)
        else:
            res = f
        enc.stdin.write(res.tobytes())
        if i % 100 == 0:
            print("  filled", i, flush=True)
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")

    after, _, _ = scan(out, W, H, finder)
    suspects = []
    for i, ds in enumerate(after[:len(plan)]):
        for d in ds:
            if d[0] >= 0.45 and any(abs(d[1] - p[0]) + abs(d[2] - p[1]) < 40 * base for p in plan[i]):
                suspects.append(i)
                break
    missed = [i for i in range(stop) if not plan[i] and dets[i] and dets[i][0][0] >= STRONG]
    report.update(still_visible_frames=suspects, possible_missed_frames=missed)
    json.dump(report, open(rp, "w"))
    print("output:", out)
    print(f"time {time.time() - t0:.0f}s, fills reused {filler.reused}")
    print("check by eye - still suspicious:", len(suspects), suspects[:30])
    print("check by eye - possibly missed:", len(missed), missed[:30])


if __name__ == "__main__":
    main()
