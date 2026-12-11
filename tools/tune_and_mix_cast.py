"""Dialogue-protected surgical Praat PSOLA pitch correction & K-weighted contour cast mixer (v2.3).

Implements the 2026-12 post-alignment production pipeline (METHODOLOGY §14.4):
1. Renders 6 equal-length raw aligned stems (`au_project/export/*.wav`) from `alignment_plan.json`.
2. Runs dialogue-protected time-varying Praat PSOLA pitch correction (`au_project/export_tuned/*.wav`)
   with 6-voice unison octave-jump folding (`全員`) and automatic non-improvement revert guard
   (`[PSOLA-REVERT]`: reverts any clip whose post-PSOLA median pitch error does not improve by >= 3c).
3. Exports a relative-path Adobe Audition 26.3 `.sesx` session (`au_project/<song>.sesx`).
4. Renders the full-cast stereo master (`output/full_cast_mix_v2.wav`):
   - Per-clip ITU-R BS.1770 K-weighted loudness calibration (never merges chorus shouts with solos).
   - Follows 60% (`±4.0 dB` cap) of the original reference's phrase-level loudness contour grouped
     by concurrent lead voice count (`CONTOUR_DB`).
   - Decouples parenthesized backing shouts (`合いの手`, `-4.2 dB` wide sub-bus) from lead vocal
     concurrency (`nv_lead`), eliminating chorus-to-solo ducking cliffs.
   - Calibrates vocal/BGM stem bus ratio (`--vocal-bgm-db`, default `-3.10 dB`) and masters to
     `-12.0 LUFS` / `<= -1.00 dBTP` (4x oversampled true peak).

All paths come strictly from CLI flags or a gitignored `.env` file (`CLOUD_SONGS_DIR`);
zero host-specific paths are hardcoded.

Usage:
    python tools/tune_and_mix_cast.py --song tokyo_winter
    python tools/tune_and_mix_cast.py --song-dir /path/to/song --vocal-bgm-db -3.10
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

from align_and_sesx import SR, export_minimal_sesx, load_repo_env, render_stems_from_plan

STEM_EXPORT_NAMES = {
    "honoka": "honoka.wav",
    "kotori": "kotori.wav",
    "umi": "umi.wav",
    "otoya": "otoya-tsukasa.wav",
    "cecil": "cecil-ai.wav",
    "camus": "camus-toya20.wav",
}

DEFAULT_CHAR_TRIM_DB = {
    "honoka": +0.0,
    "kotori": -1.3,
    "umi": +1.2,
    "otoya": +0.2,
    "cecil": -0.5,
    "camus": +1.0,
}

# Song-specific mix presets (tokyo_winter). Pass your own lists to `mix_cast_v23` for other songs.
# (t0_s, t1_s, extra_gain_db, eq_2k5_cut_db): post-chorus male solo hand-offs, tuned against the
# original's measured chorus->solo step (C1 ~0.4 dB, C2 ~0.1-0.5 dB) and R2-05 ("sounds strained").
TOKYO_WINTER_HANDOFF_RULES: list[tuple[float, float, float, float]] = [
    (68.0, 75.6, +0.8, 0.0),
    (156.0, 163.5, +0.6, -1.6),
]
# Firm up a soft first syllable (R2-04: 4:02 first `YEAH`, first 0.36 s).
TOKYO_WINTER_ONSET_BOOST: dict[str, float] = {"YEAH_YEAH_YEAH": 1.8}

BASE_PAN = {
    "honoka": -0.22,
    "kotori": 0.0,
    "umi": +0.22,
    "otoya": -0.22,
    "cecil": 0.0,
    "camus": +0.22,
}

DEFAULT_SPOKEN_RANGES = [
    (0.0, 46.0),
    (104.5, 134.1),
    (145.4, 146.92),
]


def is_spoken_dialogue(t0: float, t1: float, lbl: str, spoken_ranges: list[tuple[float, float]]) -> bool:
    mid = 0.5 * (t0 + t1)
    if any(a <= mid <= b for a, b in spoken_ranges):
        return True
    return ("合いの手" in lbl) or ("YEAH_YEAH_YEAH" in lbl) or ("ねぇ" in lbl)


def psola_shift_curve(
    seg: np.ndarray, corr_t: np.ndarray, corr_cents: np.ndarray, fmin: float, fmax: float
) -> np.ndarray:
    snd = parselmouth.Sound(seg.astype(np.float64), sampling_frequency=float(SR))
    man = call(snd, "To Manipulation", 0.01, fmin, fmax)
    pt = call(man, "Extract pitch tier")
    n_pts = int(call(pt, "Get number of points"))
    if n_pts == 0:
        return seg.copy()
    ts = [call(pt, "Get time from index", i + 1) for i in range(n_pts)]
    fs = [call(pt, "Get value at index", i + 1) for i in range(n_pts)]
    newpt = call("Create PitchTier", "corr", snd.xmin, snd.xmax)
    for t_val, f_val in zip(ts, fs):
        c_val = float(np.interp(t_val, corr_t, corr_cents))
        call(newpt, "Add point", t_val, f_val * (2.0 ** (c_val / 1200.0)))
    call([newpt, man], "Replace pitch tier")
    return np.asarray(call(man, "Get resynthesis (overlap-add)").values).ravel().astype(np.float32)


def run_psola_tuning(
    clips: list[dict],
    raw_stems: dict[str, np.ndarray],
    ref_voc: np.ndarray,
    spoken_ranges: list[tuple[float, float]],
) -> tuple[dict[str, np.ndarray], int, int]:
    """Return `(tuned_stems, n_corrected, n_reverted)` with non-improvement revert guard."""
    snd_ref = parselmouth.Sound(ref_voc.astype(np.float64), sampling_frequency=float(SR))
    p_ref = snd_ref.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=750.0)
    t_ref_grid = p_ref.xs()
    f0_ref_broad = p_ref.selected_array["frequency"]

    tuned = {k: v.copy() for k, v in raw_stems.items()}
    n_ok, n_rev = 0, 0

    for idx, c in enumerate(clips, 1):
        vk = c["voice"]
        s0, s1 = int(c["dst_start"]), int(c["dst_end"])
        t0, t1 = s0 / SR, s1 / SR
        dur = t1 - t0
        lbl = c["label"]
        if dur < 0.85 or is_spoken_dialogue(t0, t1, lbl, spoken_ranges):
            continue

        is_fem = vk in ("umi", "honoka", "kotori")
        fmin, fmax = (140.0, 780.0) if is_fem else (75.0, 500.0)
        seg = raw_stems[vk][s0:s1]

        p_seg = parselmouth.Sound(seg.astype(np.float64), sampling_frequency=float(SR)).to_pitch_ac(
            time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax
        )
        ts_local = p_seg.xs()
        f0_seg = p_seg.selected_array["frequency"]
        f0_ref_interp = np.interp(t0 + ts_local, t_ref_grid, f0_ref_broad, left=0.0, right=0.0)

        voiced = (f0_seg > 0) & (f0_ref_interp > 0)
        min_vf = 12 if dur < 1.6 else 22
        if int(np.sum(voiced)) < min_vf:
            continue

        allow_oct_down = (not is_fem) and ("全員" in lbl)
        dev_all = np.full(len(ts_local), np.nan)
        raw_d = 1200.0 * np.log2(f0_seg[voiced] / f0_ref_interp[voiced])
        if allow_oct_down:
            raw_d = np.where(np.abs(raw_d + 1200.0) < 160.0, raw_d + 1200.0, raw_d)
        dev_all[voiced] = raw_d
        valid_mask = np.isfinite(dev_all) & (np.abs(dev_all) < 160.0)
        if int(np.sum(valid_mask)) < min_vf:
            continue

        vals = dev_all[valid_mask]
        med_before = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        sub_meds = [
            float(np.median(dev_all[j : j + 100][valid_mask[j : j + 100]]))
            for j in range(0, max(1, len(dev_all) - 50), 50)
            if int(np.sum(valid_mask[j : j + 100])) >= 15
        ]
        worst_before = max(sub_meds, key=abs) if sub_meds else med_before

        is_rapid_gliss = (159.0 <= t0 <= 162.5) and (vk in ("cecil", "camus"))
        needs_tune = (abs(med_before) >= 24.0) or (abs(med_before) >= 15.0 and abs(worst_before) >= 48.0)
        if not is_rapid_gliss and ((not needs_tune) or iqr > 155.0):
            continue

        anchors = valid_mask & (np.abs(dev_all - med_before) < (185.0 if is_rapid_gliss else 140.0))
        if int(np.sum(anchors)) < (10 if dur < 1.6 else 15):
            continue

        # Note-segmented, early-transition-guarded, monotonic no-overshoot PSOLA curve (v2.4):
        # Prevents wide cross-note smoothing from smearing adjacent flat/sharp notes across scale
        # steps or misinterpreting slight singer/reference note-transition timing offsets.
        sm_frames = 39 if is_rapid_gliss else 55
        cap_c = 125.0 if is_rapid_gliss else 85.0
        strength = 0.94 if is_rapid_gliss else 0.88

        n_f = len(ts_local)
        note_corr = np.full(n_f, np.nan, dtype=np.float64)
        seg_starts = [0]
        for i_f in range(1, n_f):
            f_prev, f_cur = f0_ref_interp[i_f - 1], f0_ref_interp[i_f]
            if (f_prev <= 0) != (f_cur <= 0):
                seg_starts.append(i_f)
            elif f_prev > 0 and f_cur > 0 and abs(1200.0 * np.log2(f_cur / f_prev)) > 45.0:
                seg_starts.append(i_f)
        seg_starts.append(n_f)

        for s_i in range(len(seg_starts) - 1):
            a_f, b_f = seg_starts[s_i], seg_starts[s_i + 1]
            if f0_ref_interp[a_f] <= 0:
                continue
            has_next_voiced = (b_f < n_f) and (f0_ref_interp[min(n_f - 1, b_f)] > 0)
            er_l = 12 if s_i == 0 or f0_ref_interp[max(0, a_f - 1)] <= 0 else 6
            er_r = 11 if has_next_voiced else 3
            ia_f = min(b_f, a_f + er_l) if (b_f - a_f) > (er_l + er_r + 4) else a_f
            ib_f = max(ia_f, b_f - er_r) if (b_f - a_f) > (er_l + er_r + 4) else b_f
            if (b_f - a_f) < 5 and not is_rapid_gliss:
                continue
            core_valid = np.where(valid_mask[ia_f:ib_f])[0] + ia_f
            loc_valid = core_valid if len(core_valid) >= 4 else (np.where(valid_mask[a_f:b_f])[0] + a_f)
            if len(loc_valid) < (2 if is_rapid_gliss else 4):
                continue
            note_med = float(np.median(dev_all[loc_valid]))
            if len(loc_valid) >= 4 and abs(note_med) < 18.0 and not is_rapid_gliss:
                note_corr[a_f:b_f] = 0.0
                continue
            loc_grid = np.arange(ia_f, ib_f) if len(core_valid) >= 4 else np.arange(a_f, b_f)
            if len(loc_grid) == 0:
                continue
            loc_curve = np.interp(loc_grid, loc_valid, dev_all[loc_valid])
            w_len = min(sm_frames, max(3, len(loc_grid) // 2 * 2 + 1))
            if w_len >= 5:
                k_loc = np.hanning(w_len)
                k_loc /= k_loc.sum()
                loc_sm = np.convolve(np.pad(loc_curve, w_len // 2, mode="edge"), k_loc, mode="valid")[: len(loc_grid)]
            else:
                loc_sm = loc_curve
            c_raw = np.clip(-strength * loc_sm, -cap_c, cap_c)
            if note_med < 0:
                c_raw = np.clip(c_raw, 0.0, cap_c)
                for j_loc in loc_valid:
                    if ia_f <= j_loc < ib_f and dev_all[j_loc] > 5.0:
                        c_raw[j_loc - loc_grid[0]] = 0.0
            elif note_med > 0:
                c_raw = np.clip(c_raw, -cap_c, 0.0)
                for j_loc in loc_valid:
                    if ia_f <= j_loc < ib_f and dev_all[j_loc] < -5.0:
                        c_raw[j_loc - loc_grid[0]] = 0.0
            note_corr[loc_grid[0] : loc_grid[-1] + 1] = c_raw
            if has_next_voiced and ib_f < b_f:
                f_cur_med = float(np.median(f0_ref_interp[ia_f:ib_f])) if ib_f > ia_f else f0_ref_interp[a_f]
                nb_end = min(n_f, b_f + 12)
                vf_nxt = f0_ref_interp[b_f:nb_end]
                vf_nxt = vf_nxt[vf_nxt > 0]
                if len(vf_nxt) > 0 and f_cur_med > 0:
                    f_nxt_med = float(np.median(vf_nxt))
                    for j_tr in range(ib_f, b_f):
                        if f0_seg[j_tr] > 0 and abs(1200.0 * np.log2(f0_seg[j_tr] / f_nxt_med)) < abs(1200.0 * np.log2(f0_seg[j_tr] / f_cur_med)):
                            note_corr[j_tr] = 0.0

        fin_idx = np.where(np.isfinite(note_corr))[0]
        if len(fin_idx) < 5:
            continue
        idx_grid = np.arange(n_f)
        corr_interp = np.interp(idx_grid, fin_idx, note_corr[fin_idx])
        k_trans = np.hanning(7)
        k_trans /= k_trans.sum()
        corr_c = np.convolve(np.pad(corr_interp, 3, mode="edge"), k_trans, mode="valid").astype(np.float64)

        shifted = psola_shift_curve(seg, ts_local, corr_c, fmin, fmax)
        kk = min(len(shifted), len(seg))
        w_edge = np.ones(kk, dtype=np.float32)
        xf = min(int(0.018 * SR), kk // 4)
        if xf > 1:
            w_edge[:xf] = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            w_edge[-xf:] = np.linspace(1.0, 0.0, xf, dtype=np.float32)
        out_seg = seg[:kk] * (1.0 - w_edge) + shifted[:kk] * w_edge
        tuned[vk][s0 : s0 + kk] = out_seg

        p_after = parselmouth.Sound(out_seg.astype(np.float64), sampling_frequency=float(SR)).to_pitch_ac(
            time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax
        ).selected_array["frequency"]
        na = min(len(p_after), len(f0_ref_interp))
        ma = (p_after[:na] > 0) & (f0_ref_interp[:na] > 0)
        da = 1200.0 * np.log2(p_after[:na][ma] / f0_ref_interp[:na][ma])
        if allow_oct_down:
            da = np.where(np.abs(da + 1200.0) < 160.0, da + 1200.0, da)
        da = da[np.abs(da) < 160.0]
        med_after = float(np.median(da)) if len(da) else 0.0
        if abs(med_after) >= abs(med_before) - 3.0:
            tuned[vk][s0 : s0 + kk] = seg[:kk]
            n_rev += 1
            print(f"  [PSOLA-REVERT] #{idx:03d} {int(t0//60)}:{t0%60:05.2f} {vk:6s} | {med_before:+6.1f}c -> {med_after:+5.1f}c | {lbl}")
            continue
        n_ok += 1
        print(f"  [PSOLA] #{idx:03d} {int(t0//60)}:{t0%60:05.2f} {vk:6s} | {med_before:+6.1f}c -> {med_after:+5.1f}c | {lbl}")

    return tuned, n_ok, n_rev


# ---------------------------------------------------------------------------
# DSP & K-weighted Contour Mixing Chain
# ---------------------------------------------------------------------------
def _op(x: np.ndarray, tc: float) -> np.ndarray:
    a = np.exp(-1.0 / (tc * SR))
    return lfilter([1.0 - a], [1.0, -a], x, axis=0).astype(np.float32)


def _zsm(x: np.ndarray, tc: float) -> np.ndarray:
    a = np.exp(-1.0 / (tc * SR))
    x = lfilter([1.0 - a], [1.0, -a], x)
    return lfilter([1.0 - a], [1.0, -a], x[::-1])[::-1]


def _hpf(y: np.ndarray, fc: float) -> np.ndarray:
    return sosfilt(butter(2, fc / (SR / 2.0), btype="high", output="sos"), y, axis=0).astype(np.float32)


def _shelf(y: np.ndarray, fc: float, g: float) -> np.ndarray:
    A = 10 ** (g / 40.0)
    w0 = 2 * np.pi * fc / SR
    cw, sw = np.cos(w0), np.sin(w0)
    al = sw / 2 * np.sqrt((A + 1 / A) + 2)
    b0 = A * ((A + 1) - (A - 1) * cw + 2 * np.sqrt(A) * al)
    b1 = 2 * A * ((A - 1) - (A + 1) * cw)
    b2 = A * ((A + 1) - (A - 1) * cw - 2 * np.sqrt(A) * al)
    a0 = (A + 1) + (A - 1) * cw + 2 * np.sqrt(A) * al
    a1 = -2 * ((A - 1) + (A + 1) * cw)
    a2 = (A + 1) + (A - 1) * cw - 2 * np.sqrt(A) * al
    return lfilter(np.array([b0, b1, b2]) / a0, np.array([1.0, a1 / a0, a2 / a0]), y, axis=0).astype(np.float32)


def _peaking(y: np.ndarray, fc: float, g: float, Q: float = 0.8) -> np.ndarray:
    w0 = 2 * np.pi * fc / SR
    al = np.sin(w0) / (2 * Q)
    A = 10 ** (g / 40.0)
    cw = np.cos(w0)
    bb = np.array([1 + al * A, -2 * cw, 1 - al * A])
    aa = np.array([1 + al / A, -2 * cw, 1 - al / A])
    return lfilter(bb / aa[0], aa / aa[0], y, axis=0).astype(np.float32)


def _deess(y: np.ndarray, fc: float = 6500.0, thr: float = -28.0, r: float = 3.0) -> np.ndarray:
    hi = _hpf(y, fc)
    lo = y - hi
    e = _op(np.abs(hi.mean(1)), 0.008)
    ov = np.maximum(0.0, 20 * np.log10(e + 1e-9) - thr)
    return (lo + hi * (10 ** ((-ov * (1 - 1 / r)) / 20.0))[:, None]).astype(np.float32)


def _comp(y: np.ndarray, thr: float, r: float = 2.5, rel: float = 0.12, mk: float = 0.0) -> np.ndarray:
    e = _op(np.abs(y.mean(1)), rel)
    ov = np.maximum(0.0, 20 * np.log10(e + 1e-9) - thr)
    return (y * (10 ** ((-ov * (1 - 1 / r) + mk) / 20.0))[:, None]).astype(np.float32)


def _lim(y: np.ndarray, c: float = 0.891, look: float = 0.003, rel: float = 0.05) -> np.ndarray:
    n = max(1, int(look * SR))
    env = maximum_filter1d(np.max(np.abs(y), 1), size=2 * n + 1, mode="nearest")
    g = _op(np.minimum(1.0, c / (env + 1e-9)), rel)
    return np.clip(y * np.minimum(g, 1.0)[:, None], -c, c).astype(np.float32)


def _arms(m: np.ndarray) -> float:
    s = m[np.abs(m) > np.abs(m).max() * 0.02]
    return float(np.sqrt(np.mean(s ** 2)) + 1e-12) if len(s) else 1e-9


def kw_filter_1d(x: np.ndarray) -> np.ndarray:
    hp = sosfilt(butter(2, 100.0 / (SR / 2.0), btype="high", output="sos"), x)
    hi = sosfilt(butter(2, 1600.0 / (SR / 2.0), btype="high", output="sos"), hp)
    return (hp + 0.58 * hi).astype(np.float32)


def _leveler(y: np.ndarray, target: float, win: float = 0.8, max_boost: float = 3.5, max_cut: float = 3.5) -> np.ndarray:
    m = kw_filter_1d(y.mean(1).astype(np.float64))
    hop = int(0.02 * SR)
    rms = librosa.feature.rms(y=m.astype(np.float64), frame_length=int(0.12 * SR), hop_length=hop, center=True)[0]
    rdb = 20 * np.log10(rms + 1e-9)
    voiced = rdb > (20 * np.log10(np.max(np.abs(m)) + 1e-9) - 40.0)
    if int(voiced.sum()) < 2:
        return y
    idx = np.arange(len(rdb))
    rdb_i = np.interp(idx, idx[voiced], rdb[voiced])
    a = np.exp(-hop / (win * SR))
    lvl = lfilter([1 - a], [1, -a], rdb_i)
    lvl = lfilter([1 - a], [1, -a], lvl[::-1])[::-1]
    gdb = np.clip(20 * np.log10(target) - lvl, -max_cut, max_boost)
    g = np.interp(np.arange(len(m)), idx * hop, gdb)
    return (y * (10 ** (g / 20.0))[:, None]).astype(np.float32)


def _reverb_st(y: np.ndarray, send: float = 0.10, decay: float = 0.9, predelay: float = 0.015) -> np.ndarray:
    n = int(decay * SR)
    t = np.arange(n)

    def mk(seed: int) -> np.ndarray:
        ir = np.random.RandomState(seed).randn(n) * np.exp(-t / (decay * SR / 4.0))
        ir = sosfilt(butter(2, [350 / (SR / 2.0), 7000 / (SR / 2.0)], btype="band", output="sos"), ir)
        ir = np.concatenate([np.zeros(int(predelay * SR)), ir])
        return (ir / np.sqrt(np.sum(ir ** 2) + 1e-12)).astype(np.float32)

    wl = fftconvolve(y[:, 0], mk(7))[: len(y)]
    wr = fftconvolve(y[:, 1], mk(1234))[: len(y)]
    w = np.stack([wl, wr], 1).astype(np.float32)
    w *= _arms(y.mean(1)) / (_arms(w.mean(1)) + 1e-12)
    return (y + send * w).astype(np.float32)


def mix_cast_v23(
    clips: list[dict],
    tuned_stems: dict[str, np.ndarray],
    bgm_raw: np.ndarray,
    ref_voc: np.ndarray,
    vocal_bgm_target_db: float = -3.10,
    char_trim_db: dict[str, float] | None = None,
    handoff_rules: list[tuple[float, float, float, float]] | None = None,
    onset_boost: dict[str, float] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Render full-cast stereo master with K-weighted contour leveling & decoupled backing sub-bus.

    `handoff_rules`: (t0_s, t1_s, extra_gain_db, eq_2k5_cut_db) for male solo clips after a chorus
    (song-specific; defaults to the tokyo_winter preset). `onset_boost`: {label_substring: dB} applied
    to the first 0.36 s of matching lead clips."""
    trims = char_trim_db or DEFAULT_CHAR_TRIM_DB
    rules = TOKYO_WINTER_HANDOFF_RULES if handoff_rules is None else handoff_rules
    boosts = TOKYO_WINTER_ONSET_BOOST if onset_boost is None else onset_boost
    L_bgm = len(bgm_raw)
    bgm_kw_r = _arms(kw_filter_1d(bgm_raw.mean(1)))
    target_kw = bgm_kw_r * (10 ** (-5.2 / 20.0))
    target_kw_db = 20.0 * np.log10(target_kw)

    def role_tag(lbl: str) -> str:
        return lbl.split(":", 1)[0].strip() if ":" in lbl else lbl[:6]

    def group_same_phrase(vc_sorted: list[dict]) -> list[list[dict]]:
        groups: list[list[dict]] = []
        for c in vc_sorted:
            if groups:
                p = groups[-1][-1]
                rt_c, rt_p = role_tag(c["label"]), role_tag(p["label"])
                same_sentence = (c["label"] == p["label"]) or (bool(c.get("phrase_group")) and c.get("phrase_group") == p.get("phrase_group"))
                if (
                    same_sentence
                    and (int(c["dst_start"]) - int(p["dst_end"])) < int(0.24 * SR)
                    and (int(c["dst_end"]) - int(groups[-1][0]["dst_start"])) < int(4.8 * SR)
                ):
                    groups[-1].append(c)
                    continue
            groups.append([c])
        return groups

    ref_kw_full = kw_filter_1d(ref_voc)
    lead_clips = [c for c in clips if "合いの手" not in c["label"]]
    lead_groups: list[list[dict]] = []
    for _vk in ("honoka", "kotori", "umi", "otoya", "cecil", "camus"):
        lead_groups.extend(group_same_phrase(sorted([c for c in lead_clips if c["voice"] == _vk], key=lambda x: x["dst_start"])))

    def n_conc_grp(g: list[dict]) -> int:
        mid = (int(g[0]["dst_start"]) + int(g[-1]["dst_end"])) // 2
        return max(1, len({d["voice"] for d in lead_clips if int(d["dst_start"]) - int(0.08 * SR) <= mid < int(d["dst_end"]) + int(0.08 * SR)}))

    def ref_lvl_span(gs0: int, gs1: int) -> float | None:
        seg = ref_kw_full[gs0:gs1]
        act = seg[np.abs(seg) > np.max(np.abs(seg)) * 0.06] if len(seg) else seg
        return 20.0 * np.log10(float(np.sqrt(np.mean(act ** 2))) + 1e-12) if len(act) > int(0.05 * SR) else None

    lv_map = {id(g[0]): (n_conc_grp(g), ref_lvl_span(int(g[0]["dst_start"]), int(g[-1]["dst_end"])), g) for g in lead_groups}
    med_by_n: dict[int, list[float]] = {}
    for nc, lv, _ in lv_map.values():
        if lv is not None:
            med_by_n.setdefault(nc, []).append(lv)
    med_n = {k: float(np.median(v)) for k, v in med_by_n.items()}
    contour_db: dict[int, float] = {}
    for nc, lv, g in lv_map.values():
        if lv is not None:
            cdb = float(np.clip(0.6 * (lv - med_n[nc]), -4.0, 4.0))
            for c_item in g:
                contour_db[id(c_item)] = cdb

    vp_lead: dict[str, np.ndarray] = {}
    vp_back: dict[str, np.ndarray] = {}
    lead_act: dict[str, np.ndarray] = {}

    for vk in ("honoka", "kotori", "umi", "otoya", "cecil", "camus"):
        y_mono = _hpf(tuned_stems[vk][:, None], 75.0)[:, 0]
        if vk == "camus":
            y_mono = _peaking(y_mono[:, None], 3200.0, 1.4, Q=0.9)[:, 0]
        y_mono = (y_mono * (target_kw / _arms(kw_filter_1d(y_mono)))).astype(np.float32)

        lead_buf = np.zeros(L_bgm, dtype=np.float32)
        back_buf = np.zeros(L_bgm, dtype=np.float32)
        v_groups = group_same_phrase(sorted([x for x in clips if x["voice"] == vk], key=lambda x: x["dst_start"]))
        for grp in v_groups:
            grp_cat = np.concatenate([y_mono[int(c["dst_start"]) : int(c["dst_end"])] for c in grp]) if grp else np.zeros(1, dtype=np.float32)
            seg_kw = kw_filter_1d(grp_cat)
            act = seg_kw[np.abs(seg_kw) > np.max(np.abs(seg_kw)) * 0.06] if len(seg_kw) else seg_kw
            base_g_db = float(np.clip(target_kw_db - 20.0 * np.log10(float(np.sqrt(np.mean(act ** 2))) + 1e-12), -9.0, 10.0)) if len(act) >= int(0.05 * SR) else 0.0
            base_g_db += trims[vk] + contour_db.get(id(grp[0]), 0.0)

            for c in grp:
                s0, s1 = int(c["dst_start"]), int(c["dst_end"])
                seg = y_mono[s0:s1].copy()
                g_db = base_g_db

                t_mid = 0.5 * (s0 + s1) / SR
                if vk in ("otoya", "cecil", "camus"):
                    for r0, r1, r_gain, r_eq in rules:
                        if r0 <= t_mid <= r1:
                            g_db += r_gain
                            if r_eq:
                                seg = _peaking(seg[:, None], 2500.0, r_eq, Q=0.85)[:, 0]
                            break

                if "合いの手" in c["label"]:
                    back_buf[s0:s1] += seg * (10.0 ** ((g_db - 4.2) / 20.0))
                else:
                    b_db = next((v for k, v in boosts.items() if k in c["label"]), 0.0)
                    if b_db:
                        n_a1, n_a2 = min(len(seg), int(0.36 * SR)), min(len(seg), int(0.50 * SR))
                        env_y = np.ones(len(seg), dtype=np.float32)
                        g_y = 10.0 ** (b_db / 20.0)
                        env_y[:n_a1] = g_y
                        if n_a2 > n_a1:
                            env_y[n_a1:n_a2] = np.linspace(g_y, 1.0, n_a2 - n_a1, dtype=np.float32)
                        seg = seg * env_y
                    lead_buf[s0:s1] += seg * (10.0 ** (g_db / 20.0))

        def finish_chain(buf_1d: np.ndarray, do_lvl: bool) -> np.ndarray:
            st = np.repeat(buf_1d[:, None], 2, axis=1)
            if float(np.max(np.abs(st))) < 1e-5:
                return st
            if do_lvl:
                st = _leveler(st, target_kw * (10 ** (trims[vk] / 20.0)))
            st = _deess(st, thr=target_kw_db - 15.5)
            st = _comp(st, thr=target_kw_db + 0.5, r=2.4, rel=0.12)
            return _lim(st, c=0.89)

        vp_lead[vk] = finish_chain(lead_buf, True)
        vp_back[vk] = finish_chain(back_buf, False)
        env = _op(np.abs(vp_lead[vk].mean(1)).astype(np.float64), 0.025)
        thr = max(1e-5, float(np.max(env)) * (10 ** (-36.0 / 20.0)))
        lead_act[vk] = np.clip(_zsm((env > thr).astype(np.float64), 0.08), 0.0, 1.0)

    nv_lead = np.sum(list(lead_act.values()), axis=0)
    scale_lead = (1.0 / (np.maximum(nv_lead, 1.0) ** 0.46)).astype(np.float32)
    wpan = np.clip(_zsm(nv_lead - 1.0, 0.22), 0.0, 1.0)

    vbus = np.zeros((L_bgm, 2), np.float32)
    for vk in ("honoka", "kotori", "umi", "otoya", "cecil", "camus"):
        ang = (BASE_PAN[vk] * wpan + 1.0) * (np.pi / 4.0)
        vbus[:, 0] += vp_lead[vk][:, 0] * (np.sqrt(2.0) * np.cos(ang)).astype(np.float32) * scale_lead
        vbus[:, 1] += vp_lead[vk][:, 1] * (np.sqrt(2.0) * np.sin(ang)).astype(np.float32) * scale_lead

        ang_b = (BASE_PAN[vk] * 1.25 + 1.0) * (np.pi / 4.0)
        vbus[:, 0] += vp_back[vk][:, 0] * float(np.sqrt(2.0) * np.cos(ang_b)) * 0.58
        vbus[:, 1] += vp_back[vk][:, 1] * float(np.sqrt(2.0) * np.sin(ang_b)) * 0.58

    vbus = _reverb_st(_comp(_peaking(_shelf(vbus, 180.0, 1.5), 3800.0, 1.5), thr=target_kw_db + 6.0, r=2.0, rel=0.15), send=0.10)

    act_any = np.clip(_zsm(np.clip(nv_lead, 0.0, 1.0), 0.22), 0.0, 1.0)
    bgm_d = (bgm_raw * (10 ** (-0.8 * act_any / 20.0))[:, None]).astype(np.float32)

    rms_v = float(np.sqrt(np.mean(vbus.astype(np.float64) ** 2)) + 1e-12)
    rms_b = float(np.sqrt(np.mean(bgm_d.astype(np.float64) ** 2)) + 1e-12)
    trim_db = float(np.clip(vocal_bgm_target_db - 20.0 * np.log10(rms_v / rms_b), -6.0, 6.0))
    vbus = (vbus * (10 ** (trim_db / 20.0))).astype(np.float32)

    mix = bgm_d + vbus
    meter = pyln.Meter(SR)
    mix = _lim((mix * (10 ** ((-12.0 - meter.integrated_loudness(mix)) / 20.0))).astype(np.float32), c=0.891)
    tp = 20.0 * np.log10(
        max(
            float(np.max(np.abs(resample_poly(mix[:, 0].astype(np.float64), 4, 1)))),
            float(np.max(np.abs(resample_poly(mix[:, 1].astype(np.float64), 4, 1)))),
        )
        + 1e-12
    )
    if tp > -1.0:
        mix = (mix * (10 ** ((-1.0 - tp) / 20.0))).astype(np.float32)
        tp = -1.0
    return mix, float(meter.integrated_loudness(mix)), float(tp)


def main() -> int:
    load_repo_env()
    ap = argparse.ArgumentParser(description="Surgical PSOLA pitch correction + K-weighted contour cast mixer (v2.3)")
    ap.add_argument("--song", help="Song directory name under CLOUD_SONGS_DIR")
    ap.add_argument("--song-dir", help="Explicit path to song root containing input/, au_project/, output/")
    ap.add_argument("--plan", default="au_project/alignment_plan.json", help="Path to alignment_plan.json")
    ap.add_argument("--vocal-bgm-db", type=float, default=-3.10, help="Target vocal/BGM stem bus ratio in dB (default: -3.10)")
    args = ap.parse_args()

    if args.song_dir:
        song_dir = Path(args.song_dir)
    elif args.song and os.environ.get("CLOUD_SONGS_DIR"):
        song_dir = Path(os.environ["CLOUD_SONGS_DIR"]) / args.song
    else:
        raise SystemExit("Provide --song-dir or (--song with CLOUD_SONGS_DIR in .env)")

    au_dir = song_dir / "au_project"
    in_dir = song_dir / "input"
    out_dir = song_dir / "output"
    exp_dir = au_dir / "export"
    tuned_dir = au_dir / "export_tuned"
    for d in (exp_dir, tuned_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    plan_p = Path(args.plan) if Path(args.plan).is_absolute() else (song_dir / args.plan)
    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    L_bgm = int(plan["duration_samples"])

    render_stems_from_plan(au_dir, plan)
    raw_stems = {vk: sf.read(str(exp_dir / fn), always_2d=False)[0].astype(np.float32) for vk, fn in STEM_EXPORT_NAMES.items()}

    ref_voc = sf.read(str(in_dir / "orig_6seiyuu_vocals_aligned.wav"), always_2d=True)[0].mean(1).astype(np.float32)
    bgm_raw = sf.read(str(in_dir / "off_vocal_BGM.wav"), always_2d=True)[0][:L_bgm].astype(np.float32)
    if bgm_raw.shape[1] == 1:
        bgm_raw = np.repeat(bgm_raw, 2, axis=1)

    tuned_stems, n_ok, n_rev = run_psola_tuning(plan["clips"], raw_stems, ref_voc, DEFAULT_SPOKEN_RANGES)
    for vk, fn in STEM_EXPORT_NAMES.items():
        sf.write(str(tuned_dir / fn), tuned_stems[vk], SR, subtype="PCM_24")
    if (exp_dir / "offvocal.wav").is_file():
        shutil.copy2(str(exp_dir / "offvocal.wav"), str(tuned_dir / "offvocal.wav"))
    print(f"PSOLA complete: {n_ok} tuned, {n_rev} reverted (0 worse pitch).")

    export_minimal_sesx(au_dir, plan, au_dir / f"{song_dir.name}.sesx")

    mix, lufs, tp = mix_cast_v23(plan["clips"], tuned_stems, bgm_raw, ref_voc, vocal_bgm_target_db=args.vocal_bgm_db)
    sf.write(str(out_dir / "full_cast_mix_v2.wav"), mix, SR, subtype="PCM_24")
    sf.write(str(out_dir / "preview_cast_mix.wav"), mix, SR, subtype="PCM_24")
    print(f"Wrote full_cast_mix_v2.wav | {L_bgm/SR:.2f}s | {lufs:.2f} LUFS | {tp:.2f} dBTP")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
