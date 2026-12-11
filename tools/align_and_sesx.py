"""Generic sub-millisecond multi-feature phrase aligner, post-pass sub-phrase refiner & Audition .sesx builder.

Implements the 2026-12 automatic alignment & session generation pipeline (METHODOLOGY §14.1 - §14.2, v2.3):
- Exact rational polyphase resampling (40kHz RVC -> 44.1kHz float32 `Conformed Files/`).
- 0.726 ms (`hop=32 @ 44.1kHz`) joint multi-feature representation:
  36-band log-mel onset spectral flux + high-frequency plosive flux + log-RMS envelope
  + envelope derivative + Praat C++ octave-invariant pitch phasor (sin/cos 2*pi*log2(f0)).
- Partner-voice unison locking on duets/ensembles + minimum-RMS consonant valley splitting.
- v2.3 post-pass sub-phrase refinement (`refine_plan_clips`): splits intra-phrase breath/stop
  silences (`<= -43..-52 dB`, never mid-vowel) and corrects sub-phrase drift only when
  gender-gated F0-contour lag and envelope lag agree (solo) or high-correlation unison takes drift
  from the group anchor (`>= 30 ms`), followed by symmetric silence-only overlap trimming.
- Non-destructive Adobe Audition `.sesx` (`version="1.9"`) XML project export + equal-length
  per-character WAV stem rendering (`au_project/export/`).

All paths come strictly from CLI flags or a gitignored `.env` file (see `../local.env.example`);
no host-specific paths are hardcoded here.

Usage:
    python tools/align_and_sesx.py --song tokyo_winter --plan au_project/alignment_plan.json
    python tools/align_and_sesx.py --song tokyo_winter --plan au_project/alignment_plan.json --refine
"""
from __future__ import annotations

import argparse
import json
import os
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import librosa
import numpy as np
import parselmouth
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve, resample_poly

REPO_ROOT = Path(__file__).resolve().parent.parent
SR = 44100
HOP = 32  # 0.72562358 ms @ 44.1kHz
HE = int(0.01 * SR)  # 10 ms frame for post-pass refinement
FEM_VOICES = {"umi", "honoka", "kotori"}


def load_repo_env() -> None:
    env_file = REPO_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def conform_40k_to_44k(src_wav: Path, dst_wav: Path) -> Path:
    """Resample 40kHz RVC float output to 44.1kHz float32 via exact 441/400 polyphase filter."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    y, sr_in = sf.read(str(src_wav), always_2d=False)
    if y.ndim == 2:
        y = y.mean(1)
    if sr_in != SR:
        g = int(np.gcd(SR, sr_in))
        y = resample_poly(y.astype(np.float64), SR // g, sr_in // g).astype(np.float32)
    else:
        y = y.astype(np.float32)
    sf.write(str(dst_wav), y, SR, subtype="FLOAT")
    return dst_wav


def extract_features(y: np.ndarray, fmin: float = 75.0, fmax: float = 900.0) -> dict[str, np.ndarray]:
    """Extract 0.726ms resolution onset, envelope, and octave-invariant pitch phasor features."""
    n_frames = len(y) // HOP
    y_trim = y[: n_frames * HOP]
    rms = np.sqrt(np.mean(y_trim.reshape(n_frames, HOP) ** 2, axis=1)).astype(np.float32)
    env = np.log1p(60.0 * rms).astype(np.float32)

    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=36, fmin=120, fmax=8000, center=True
    )[:, :n_frames]
    logS = np.log1p(80.0 * S)
    dlogS = np.maximum(0.0, np.diff(logS, axis=1, prepend=logS[:, :1]))
    flux = gaussian_filter1d(dlogS.mean(axis=0).astype(np.float32), sigma=10.0)
    hiflux = gaussian_filter1d(dlogS[22:, :].mean(axis=0).astype(np.float32), sigma=8.0)
    denv = np.maximum(0.0, np.diff(gaussian_filter1d(env, sigma=8.0), prepend=env[:1])).astype(np.float32)

    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(SR))
    pitch = snd.to_pitch_ac(time_step=256.0 / SR, pitch_floor=fmin, pitch_ceiling=fmax)
    f0 = pitch.selected_array["frequency"]
    t_p = pitch.xs()
    t_f = (np.arange(n_frames) + 0.5) * (HOP / SR)
    voiced_p = (f0 > 0.0).astype(np.float32)
    ang_p = 2.0 * np.pi * np.log2(np.maximum(f0, 1.0))
    ps = np.interp(t_f, t_p, np.sin(ang_p) * voiced_p, left=0.0, right=0.0).astype(np.float32)
    pc = np.interp(t_f, t_p, np.cos(ang_p) * voiced_p, left=0.0, right=0.0).astype(np.float32)
    vm = np.interp(t_f, t_p, voiced_p, left=0.0, right=0.0).astype(np.float32)
    return {"env": env, "flux": flux, "hiflux": hiflux, "denv": denv, "ps": ps, "pc": pc, "vm": vm, "rms": rms}


def xcorr_valid(ref_arr: np.ndarray, pat_arr: np.ndarray) -> np.ndarray:
    s = float(np.std(pat_arr))
    p = ((pat_arr - float(np.mean(pat_arr))) / s if s > 1e-8 else np.zeros_like(pat_arr)).astype(np.float32)
    r = ref_arr.astype(np.float32)
    L = len(p)
    ones = np.ones(L, dtype=np.float32)
    num = fftconvolve(r, p[::-1], mode="valid")
    r_sum = fftconvolve(r, ones, mode="valid")
    r_sq = fftconvolve(r * r, ones, mode="valid")
    r_var = np.maximum(r_sq - (r_sum * r_sum) / float(L), 1e-6)
    return num / (np.sqrt(r_var * float(L)) + 1e-6)


def align_clip(
    src_feat: dict[str, np.ndarray],
    tgt_feat: dict[str, np.ndarray],
    src_s: float,
    src_e: float,
    exp_tgt_s: float,
    search_minus: float,
    search_plus: float,
    prior_sigma_s: float | None = 0.15,
    prior_weight: float = 0.12,
    partner_feat: dict[str, np.ndarray] | None = None,
    partner_weight: float = 0.50,
    onset_focus_s: float | None = None,
) -> tuple[int, float, float]:
    """Align [src_s, src_e] to target timeline within [exp_tgt_s - search_minus, exp_tgt_s + search_plus]."""
    eff_e = min(src_e, src_s + onset_focus_s) if onset_focus_s is not None else src_e
    f_s0 = max(0, int(round(src_s * SR / HOP)))
    f_e0 = min(len(src_feat["env"]), int(round(eff_e * SR / HOP)))
    Lp = f_e0 - f_s0
    f_exp = int(round(exp_tgt_s * SR / HOP))
    f_lo = max(0, f_exp - int(round(search_minus * SR / HOP)))
    f_hi = min(len(tgt_feat["env"]) - Lp, f_exp + int(round(search_plus * SR / HOP)))
    if f_hi <= f_lo or Lp < 8:
        return int(round(exp_tgt_s * SR)), 0.0, 0.0
    win_end = f_hi + Lp

    def score_against(tf: dict[str, np.ndarray]) -> np.ndarray:
        sc = (
            0.35 * xcorr_valid(tf["flux"][f_lo:win_end], src_feat["flux"][f_s0:f_e0])
            + 0.15 * xcorr_valid(tf["hiflux"][f_lo:win_end], src_feat["hiflux"][f_s0:f_e0])
            + 0.28 * xcorr_valid(tf["env"][f_lo:win_end], src_feat["env"][f_s0:f_e0])
            + 0.22 * xcorr_valid(tf["denv"][f_lo:win_end], src_feat["denv"][f_s0:f_e0])
        )
        v_frac = float(np.mean(src_feat["vm"][f_s0:f_e0] > 0.5))
        if v_frac >= 0.22:
            dot_p = fftconvolve(tf["ps"][f_lo:win_end], src_feat["ps"][f_s0:f_e0][::-1], mode="valid") + fftconvolve(
                tf["pc"][f_lo:win_end], src_feat["pc"][f_s0:f_e0][::-1], mode="valid"
            )
            norm_p = fftconvolve(tf["vm"][f_lo:win_end], src_feat["vm"][f_s0:f_e0][::-1], mode="valid") + 0.08 * Lp
            w_p = min(0.36, 0.46 * v_frac)
            sc = (1.0 - w_p) * sc + w_p * (dot_p / norm_p)
        return sc

    raw_sc = score_against(tgt_feat)
    if partner_feat is not None and float(np.mean(partner_feat["rms"][f_lo:win_end])) > 1e-4:
        p_sc = score_against(partner_feat)
        k = min(len(raw_sc), len(p_sc))
        raw_sc = (1.0 - partner_weight) * raw_sc[:k] + partner_weight * p_sc[:k]

    cand_frames = np.arange(f_lo, f_lo + len(raw_sc))
    penalized = raw_sc.copy()
    if prior_sigma_s is not None and prior_sigma_s > 0:
        dt_s = (cand_frames - f_exp) * (HOP / SR)
        penalized = penalized - prior_weight * ((dt_s / prior_sigma_s) ** 2)

    best_idx = int(np.argmax(penalized))
    best_frame = int(cand_frames[best_idx])
    return best_frame * HOP, float(raw_sc[best_idx]), (best_frame - f_exp) * (HOP / SR) * 1000.0


# ---------------------------------------------------------------------------
# Post-pass intra-phrase silence-split refinement (v2.3)
# ---------------------------------------------------------------------------
def _envdb(y: np.ndarray) -> np.ndarray:
    m = len(y) // HE
    if m <= 0:
        return np.full(1, -90.0)
    return 20.0 * np.log10(np.sqrt(np.mean(y[: m * HE].reshape(m, HE) ** 2, axis=1)) + 1e-9)


def _internal_silences(seg: np.ndarray, min_gap_s: float) -> list[tuple[int, int]]:
    e = _envdb(seg)
    thr = min(-43.0, max(float(e.max()) - 34.0, -52.0))
    sil = e < thr
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(sil):
        if sil[i]:
            j = i
            while j < len(sil) and sil[j]:
                j += 1
            if (j - i) * 0.01 >= min_gap_s and i >= 25 and j <= len(sil) - 25:
                runs.append((i * HE, j * HE))
            i = j
        else:
            i += 1
    return runs


def _env_lag(target: np.ndarray, t0: int, ours: np.ndarray, max_ms: int) -> tuple[float, float]:
    """Lag (ms) of `ours` (placed at sample `t0`) vs `target`; >0 means `ours` is late."""
    eo = np.maximum(_envdb(ours), -60.0)
    mL = max_ms // 10
    a0 = max(0, t0 - mL * HE)
    et = np.maximum(_envdb(target[a0 : t0 + len(ours) + mL * HE]), -60.0)
    best, bc = 0.0, -1.0
    eo_z = eo - eo.mean()
    for lag in range(-mL, mL + 1):
        k = (t0 - a0) // HE - lag
        if k < 0 or k + len(eo) > len(et):
            continue
        seg = et[k : k + len(eo)]
        sz = seg - seg.mean()
        cc = float(np.dot(eo_z, sz) / (np.linalg.norm(eo_z) * np.linalg.norm(sz) + 1e-9))
        if cc > bc:
            bc, best = cc, lag * 10.0
    return best, bc


def _f0_lag(
    target: np.ndarray, t0: int, ours: np.ndarray, male: bool, max_ms: int, target_male: bool | None = None
) -> float | None:
    """F0-contour lag of `ours` vs `target`. `male` sets the pitch range for `ours`; `target_male`
    (default = `male`) sets it for the target, so a male duet voice can be compared against its
    female partner (octave-folded difference keeps the comparison octave-invariant)."""
    rng = lambda is_m: (75.0, 330.0) if is_m else (170.0, 800.0)
    t_male = male if target_male is None else target_male
    pad = max_ms / 1000.0 + 0.03
    a0 = max(0, int(t0 - pad * SR))

    def f0_log2(y: np.ndarray, is_m: bool) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = rng(is_m)
        p = parselmouth.Sound(y.astype(np.float64), float(SR)).to_pitch_ac(
            time_step=0.01, pitch_floor=lo, pitch_ceiling=hi
        )
        f = p.selected_array["frequency"]
        return p.xs(), np.where(f > 0, np.log2(np.maximum(f, 1.0)), np.nan)

    tr, lr = f0_log2(target[a0 : int(t0 + len(ours) + pad * SR)], t_male)
    tr = tr + a0 / SR
    ts, ls = f0_log2(ours, male)
    ts = ts + t0 / SR
    errs: list[tuple[float, float]] = []
    for lag in np.arange(-max_ms, max_ms + 1, 10) / 1000.0:
        rv = np.interp(ts - lag, tr, lr, left=np.nan, right=np.nan)
        ok = np.isfinite(rv) & np.isfinite(ls)
        if ok.sum() < 15:
            errs.append((float(lag), np.inf))
            continue
        d = (ls[ok] - rv[ok]) * 1200.0
        d = (d + 600.0) % 1200.0 - 600.0
        d -= np.median(d)
        errs.append((float(lag), float(np.mean(np.abs(d)))))
    fin = [e for e in errs if np.isfinite(e[1])]
    if not fin:
        return None
    best = min(fin, key=lambda e: e[1])
    at0 = [e for e in errs if abs(e[0]) < 1e-9][0][1]
    if not np.isfinite(at0) or best[1] > 0.90 * at0:
        return None
    return best[0] * 1000.0


def refine_clip(
    c: dict,
    conf_cache: dict[str, np.ndarray],
    target: np.ndarray,
    male: bool,
    min_gap_s: float,
    min_shift_ms: float,
    use_f0_required: bool,
    target_male: bool | None = None,
) -> list[dict]:
    """Split clip at verified internal silences (`<= -43 dB`) and shift drifted sub-phrases."""
    clip_y = conf_cache[c["file_44k"]][c["src_in"] : c["src_out"]]
    runs = _internal_silences(clip_y, min_gap_s)
    pts = [0] + [(a + b) // 2 for a, b in runs] + [c["src_out"] - c["src_in"]]
    gaps = [0.0] + [(b - a) / SR * 1000.0 - 10.0 for a, b in runs] + [0.0]
    shifts: list[float] = []
    any_shift = False
    for k in range(len(pts) - 1):
        seg = clip_y[pts[k] : pts[k + 1]]
        t0 = c["dst_start"] + pts[k]
        if len(seg) < int(0.30 * SR):
            shifts.append(0.0)
            continue
        el, ec = _env_lag(target, t0, seg, 90)
        fl = _f0_lag(target, t0, seg, male, 90, target_male)
        if fl is not None and abs(fl) >= 80.0:
            fl = None  # an F0 lag pinned at the search edge is not an estimate; never let it veto
        if fl is None:
            ok = (not use_f0_required) and len(seg) >= int(0.45 * SR) and ec >= 0.78 and abs(el) >= min_shift_ms
            est = el
        else:
            min_ec = 0.50 if (use_f0_required and abs(el - fl) <= 25.0) else 0.65
            ok = ec >= min_ec and abs(el) >= min_shift_ms and abs(el - fl) <= 35.0 and abs(fl) >= min_shift_ms * 0.6
            est = 0.5 * (el + fl)
        sh = float(np.clip(-est, -70.0, 70.0)) if ok else 0.0
        if abs(el) >= 80.0:
            sh = 0.0  # envelope lag pinned at the +-90 ms search edge is not a usable estimate
        if sh < 0 and k > 0:
            sh = max(sh, -gaps[k])
        if sh > 0 and k < len(pts) - 2:
            sh = min(sh, gaps[k + 1])
        if abs(sh) < min_shift_ms * 0.6:
            sh = 0.0
        any_shift |= sh != 0.0
        shifts.append(sh)
    if not any_shift:
        return [c]
    parts: list[dict] = []
    for k in range(len(pts) - 1):
        p = dict(c)
        p["src_in"] = c["src_in"] + pts[k]
        p["src_out"] = c["src_in"] + pts[k + 1]
        d = int(round(shifts[k] / 1000.0 * SR))
        p["dst_start"] = c["dst_start"] + pts[k] + d
        p["dst_end"] = p["dst_start"] + (p["src_out"] - p["src_in"])
        if k > 0:
            p["fade_in"] = 308
        if k < len(pts) - 2:
            p["fade_out"] = 308
        p["refine_shift_ms"] = round(shifts[k], 1)
        parts.append(p)
    return parts


def resolve_same_voice_overlaps(clips: list[dict]) -> int:
    """Symmetrically trim same-track overlaps inside bounding silences."""
    clips.sort(key=lambda c: (c["dst_start"], c["voice"]))
    by_voice: dict[str, list[dict]] = {}
    for c in clips:
        by_voice.setdefault(c["voice"], []).append(c)
    fixes = 0
    for vc in by_voice.values():
        vc.sort(key=lambda c: c["dst_start"])
        for i in range(1, len(vc)):
            p_c, n_c = vc[i - 1], vc[i]
            if n_c["dst_start"] < p_c["dst_end"]:
                ov = p_c["dst_end"] - n_c["dst_start"]
                h1 = ov // 2
                h2 = ov - h1
                p_c["dst_end"] -= h1
                p_c["src_out"] -= h1
                n_c["dst_start"] += h2
                n_c["src_in"] += h2
                fixes += 1
    return fixes


def refine_plan_clips(
    clips: list[dict],
    conf_cache: dict[str, np.ndarray],
    L_bgm: int,
    ref_voc: np.ndarray | None = None,
    solo_labels: tuple[str, ...] = (),
) -> list[dict]:
    """Run v2.3 solo + unison intra-phrase silence-split refinement on `clips`."""
    cur = list(clips)
    if ref_voc is not None and solo_labels:
        nxt: list[dict] = []
        for c in cur:
            if c["label"] in solo_labels:
                is_f = c["voice"] in FEM_VOICES
                nxt.extend(refine_clip(c, conf_cache, ref_voc, not is_f, 0.03, 25.0, True))
            else:
                nxt.append(c)
        cur = nxt

    def render_voice(vk: str) -> np.ndarray:
        out = np.zeros(L_bgm, dtype=np.float32)
        for c in cur:
            if c["voice"] == vk:
                seg = conf_cache[c["file_44k"]][c["src_in"] : c["src_out"]]
                out[c["dst_start"] : c["dst_start"] + len(seg)] += seg[: max(0, L_bgm - c["dst_start"])]
        return out

    rendered_all = {v: render_voice(v) for v in ("umi", "honoka", "kotori", "otoya", "cecil", "camus")}
    duet_partner_f = {"otoya": "honoka", "cecil": "kotori", "camus": "umi"}
    nxt = []
    for c in cur:
        vk = c["voice"]
        is_f = vk in FEM_VOICES
        if "合いの手" in c["label"] or (c["dst_end"] - c["dst_start"]) < int(1.1 * SR):
            nxt.append(c)
            continue
        anc = "umi" if is_f else "otoya"
        grp = [
            d
            for d in cur
            if d["voice"] == anc
            and min(c["dst_end"], d["dst_end"]) - max(c["dst_start"], d["dst_start"]) > 0.5 * (c["dst_end"] - c["dst_start"])
        ]
        if vk != anc and grp and (c["dst_end"] - c["dst_start"]) >= int(1.5 * SR):
            nxt.extend(refine_clip(c, conf_cache, rendered_all[anc], not is_f, 0.05, 30.0, False))
            continue
        # v2.5 (R3-01 / R3-02): For 2-voice spoken/sung duets (`合`) where neither umi nor otoya is the
        # active anchor (e.g. `kotori + cecil`), lock the male duet voice to its female duet partner
        # across verified >= 30 ms consonant/glottal silences (>= 20 ms shift threshold)!
        p_fem = duet_partner_f.get(vk)
        if p_fem and "合" in c["label"]:
            p_grp = [
                d
                for d in cur
                if d["voice"] == p_fem
                and min(c["dst_end"], d["dst_end"]) - max(c["dst_start"], d["dst_start"]) > 0.4 * (c["dst_end"] - c["dst_start"])
            ]
            if p_grp:
                nxt.extend(refine_clip(c, conf_cache, rendered_all[p_fem], True, 0.03, 20.0, False, target_male=False))
                continue
        nxt.append(c)
    resolve_same_voice_overlaps(nxt)
    return nxt


def render_stems_from_plan(au_dir: Path, plan: dict) -> None:
    """Render equal-length 44.1kHz PCM_24 character stems to `au_project/export/`."""
    conf_dir = au_dir / "Conformed Files"
    exp_dir = au_dir / "export"
    exp_dir.mkdir(parents=True, exist_ok=True)
    L_bgm = int(plan["duration_samples"])
    clips = plan["clips"]

    stem_names = {
        "honoka": "honoka.wav",
        "kotori": "kotori.wav",
        "umi": "umi.wav",
        "otoya": "otoya-tsukasa.wav",
        "cecil": "cecil-ai.wav",
        "camus": "camus-toya20.wav",
    }
    cache: dict[str, np.ndarray] = {}
    for c in clips:
        fn = c["file_44k"]
        if fn not in cache:
            y, sr_f = sf.read(str(conf_dir / fn), always_2d=False)
            assert sr_f == SR
            cache[fn] = (y.mean(1) if y.ndim == 2 else y).astype(np.float32)

    for vk, out_fn in stem_names.items():
        buf = np.zeros(L_bgm, dtype=np.float32)
        for c in [x for x in clips if x["voice"] == vk]:
            seg = cache[c["file_44k"]][c["src_in"] : c["src_out"]].copy()
            fi, fo = int(c["fade_in"]), int(c["fade_out"])
            if 1 < fi < len(seg):
                seg[:fi] *= np.sin(np.linspace(0.0, 0.5 * np.pi, fi, dtype=np.float32)) ** 2
            if 1 < fo < len(seg):
                seg[-fo:] *= np.cos(np.linspace(0.0, 0.5 * np.pi, fo, dtype=np.float32)) ** 2
            buf[c["dst_start"] : c["dst_end"]] += seg
        sf.write(str(exp_dir / out_fn), buf, SR, subtype="PCM_24")


def export_minimal_sesx(au_dir: Path, plan: dict, out_sesx: Path) -> None:
    """Generate a self-contained relative-path Adobe Audition 26.3 `.sesx` multi-track project."""
    L_bgm = int(plan["duration_samples"])
    clips = plan["clips"]
    rel_files: list[str] = ["off_vocal_BGM.wav"]
    for ref_fn in ("orig_6seiyuu_mix_aligned.wav", "orig_6seiyuu_vocals_aligned.wav"):
        if (au_dir / "Conformed Files" / ref_fn).is_file():
            rel_files.append(f"Conformed Files/{ref_fn}")
    for c in clips:
        rp = f"Conformed Files/{c['file_44k']}"
        if rp not in rel_files:
            rel_files.append(rp)

    fid_map = {Path(rp).name: idx for idx, rp in enumerate(rel_files)}
    ch_map = {idx: sf.info(str(au_dir / rp)).channels for idx, rp in enumerate(rel_files)}

    def ng() -> str:
        return str(uuid.uuid4())

    def clip_xml(cid: int, z: int, fid: int, name: str, sp: int, ep: int, si: int, so: int, fi: int, fo: int, locked: bool) -> str:
        clen = ep - sp
        chs = (
            '            <channel index="0" sourceIndex="0"/>\n            <channel index="1" sourceIndex="1"/>'
            if ch_map[fid] == 2
            else '            <channel index="0" sourceIndex="0"/>'
        )
        sname = xml_escape(name, {'"': "&quot;", "'": "&apos;"})
        return (
            f'        <audioClip clipAutoCrossfade="true" crossFadeHeadClipID="-1" crossFadeTailClipID="-1" '
            f'endPoint="{ep}" fileID="{fid}" hue="-1" id="{cid}" lockedInTime="{"true" if locked else "false"}" '
            f'looped="false" name="{sname}" offline="false" select="false" sourceInPoint="{si}" sourceOutPoint="{so}" '
            f'startPoint="{sp}" zOrder="{z}">\n'
            f'          <component componentGuid="{ng()}" componentID="Audition.Fader" id="clipGain" name="volume" powered="true">'
            f'<parameter index="0" name="volume" parameterValue="1"/><parameter index="1" name="static gain" parameterValue="1"/></component>\n'
            f'          <component componentGuid="{ng()}" componentID="Audition.Mute" id="clipMute" name="Mute" powered="true">'
            f'<parameter index="0" parameterValue="0"/><parameter index="1" name="mute" parameterValue="0"/></component>\n'
            f'          <component componentGuid="{ng()}" componentID="Audition.StereoPanner" id="clipPan" name="StereoPanner" powered="true">'
            f'<parameter index="0" name="Pan" parameterValue="0"/></component>\n'
            f'          <fadeIn crossFadeLinkType="linkedAsymmetric" endPoint="{fi}" shape="19" startPoint="0" type="log"/>\n'
            f'          <fadeOut crossFadeLinkType="linkedAsymmetric" endPoint="{clen}" shape="19" startPoint="{max(0, clen-fo)}" type="log"/>\n'
            f'          <channelMap>\n{chs}\n          </channelMap>\n        </audioClip>'
        )

    def track_xml(tid: int, idx: int, name: str, hue: int, muted: bool, cxmls: list[str]) -> str:
        mv = "1" if muted else "0"
        return (
            f'      <audioTrack automationLaneOpenState="false" id="{tid}" index="{idx}" select="false" visible="true">\n'
            f'        <trackParameters trackHeight="109" trackHue="{hue}" trackMinimized="false"><name>{xml_escape(name)}</name></trackParameters>\n'
            f'        <trackAudioParameters audioChannelType="stereo" automationMode="1" monitoring="false" recordArmed="false" solo="false" soloSafe="false">\n'
            f'          <trackOutput outputID="10000" type="trackID"/><trackInput inputID="1"/>\n'
            f'          <component componentGuid="{ng()}" componentID="Audition.Fader" id="trackFader" name="volume" powered="true">'
            f'<parameter index="0" name="volume" parameterValue="1"/><parameter index="1" name="static gain" parameterValue="1"/></component>\n'
            f'          <component componentGuid="{ng()}" componentID="Audition.Mute" id="trackMute" name="Mute" powered="true">'
            f'<parameter index="0" parameterValue="{mv}"/><parameter index="1" name="mute" parameterValue="{mv}"/></component>\n'
            f'          <component componentGuid="{ng()}" componentID="Audition.StereoPanner" id="trackPan" name="StereoPanner" powered="true">'
            f'<parameter index="0" name="Pan" parameterValue="0"/></component>\n'
            f'        </trackAudioParameters>\n' + "\n".join(cxmls) + "\n      </audioTrack>"
        )

    txmls = []
    z = 0
    txmls.append(track_xml(10001, 1, "off_vocal_BGM", 160, False, [clip_xml(0, z, 0, "off_vocal_BGM", 0, L_bgm, 0, L_bgm, 0, 0, True)])); z += 1
    t_idx = 2
    for ref_fn in ("orig_6seiyuu_mix_aligned.wav", "orig_6seiyuu_vocals_aligned.wav"):
        if ref_fn in fid_map:
            txmls.append(track_xml(10000 + t_idx, t_idx, f"{ref_fn} (ref)", 310, True, [clip_xml(0, z, fid_map[ref_fn], ref_fn, 0, L_bgm, 0, L_bgm, 0, 0, True)]))
            z += 1; t_idx += 1
    for vk, tname, hue in [
        ("honoka", "honoka", 28), ("kotori", "kotori", 88), ("umi", "umi", 205),
        ("otoya", "otoya-tsukasa", 14), ("cecil", "cecil-ai", 132), ("camus", "camus-toya20", 232),
    ]:
        vcs = sorted([c for c in clips if c["voice"] == vk], key=lambda x: x["dst_start"])
        cxmls = []
        for cid, c in enumerate(vcs):
            cxmls.append(clip_xml(cid, z, fid_map[c["file_44k"]], c["label"], c["dst_start"], c["dst_end"], c["src_in"], c["src_out"], c["fade_in"], c["fade_out"], False))
            z += 1
        txmls.append(track_xml(10000 + t_idx, t_idx, tname, hue, False, cxmls))
        t_idx += 1

    f_lines = [
        f'    <file id="{idx}" mediaHandler="AmioWav" relativePath="{xml_escape(rp, {chr(34): "&quot;"})}"/>'
        for idx, rp in enumerate(rel_files)
    ]
    xml_text = (
        '<?xml version="1.0" encoding="UTF-8" standalone="no" ?>\n<!DOCTYPE sesx>\n<sesx version="1.9">\n'
        f'  <session appVersion="26.3" audioChannelType="stereo" bitDepth="32" duration="{L_bgm}" sampleRate="{SR}">\n'
        '    <tracks>\n' + "\n".join(txmls) + "\n"
        f'      <masterTrack id="10000" index="{t_idx}" select="false" visible="true"><trackParameters><name>Master</name></trackParameters>'
        '<trackAudioParameters audioChannelType="stereo" solo="false" soloSafe="true"><trackOutput outputID="1" type="hardwareOutput"/></trackAudioParameters></masterTrack>\n'
        '    </tracks>\n  </session>\n  <files>\n' + "\n".join(f_lines) + "\n  </files>\n</sesx>\n"
    )
    ET.fromstring(xml_text)
    out_sesx.write_text(xml_text, encoding="utf-8")


def main() -> int:
    load_repo_env()
    ap = argparse.ArgumentParser(description="Render aligned 44.1kHz stems & Audition .sesx from alignment_plan.json")
    ap.add_argument("--song", help="Song directory name under CLOUD_SONGS_DIR")
    ap.add_argument("--song-dir", help="Explicit path to song root containing au_project/")
    ap.add_argument("--plan", default="au_project/alignment_plan.json", help="Relative or absolute path to alignment_plan.json")
    ap.add_argument("--refine", action="store_true", help="Run v2.3 post-pass sub-phrase silence-split refinement before export")
    args = ap.parse_args()

    if args.song_dir:
        song_dir = Path(args.song_dir)
    elif args.song and os.environ.get("CLOUD_SONGS_DIR"):
        song_dir = Path(os.environ["CLOUD_SONGS_DIR"]) / args.song
    else:
        raise SystemExit("Provide --song-dir or (--song with CLOUD_SONGS_DIR in .env)")

    plan_p = Path(args.plan) if Path(args.plan).is_absolute() else (song_dir / args.plan)
    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    au_dir = song_dir / "au_project"
    if args.refine:
        conf_dir = au_dir / "Conformed Files"
        cache: dict[str, np.ndarray] = {}
        for c in plan["clips"]:
            fn = c["file_44k"]
            if fn not in cache:
                y, _ = sf.read(str(conf_dir / fn), always_2d=False)
                cache[fn] = (y.mean(1) if y.ndim == 2 else y).astype(np.float32)
        ref_p = song_dir / "input" / "orig_6seiyuu_vocals_aligned.wav"
        ref_v = sf.read(str(ref_p), always_2d=True)[0].mean(1).astype(np.float32) if ref_p.is_file() else None
        plan["clips"] = refine_plan_clips(plan["clips"], cache, int(plan["duration_samples"]), ref_v)
        plan_p.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    render_stems_from_plan(au_dir, plan)
    sesx_name = f"{song_dir.name}.sesx"
    export_minimal_sesx(au_dir, plan, au_dir / sesx_name)
    print(f"Rendered 6 stems + {sesx_name} ({len(plan['clips'])} clips)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
