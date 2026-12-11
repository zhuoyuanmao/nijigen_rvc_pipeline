"""Dialogue-protected surgical Praat PSOLA pitch correction & K-weighted contour cast mixer (v2.6).

Implements the 2026-12 post-alignment production pipeline (METHODOLOGY §14.4):
1. Renders 6 equal-length raw aligned stems (`au_project/export/*.wav`) from `alignment_plan.json`.
2. Runs dialogue-protected surgical Praat PSOLA pitch correction (`au_project/export_tuned/*.wav`):
   - Gender-gated, 7-frame (70 ms) median-despiked reference F0 (prevents opposite-gender backing shouts
     and 1-3 frame consonant dips from contaminating reference pitch).
   - Supports sub-split sung clips down to `0.36 s` (`min_vf = 7`), fast-scoop protection (`>38 c / 10 ms`),
     bipolar single-note drift convergence, and steady-plateau timing consensus (`±60 ms`).
   - Per-clip tight Manipulation pitch bounds (eliminates internal Praat octave-jump pulse glitches) and
     voiced-run-coherent zero-shift waveform bypass (transitions strictly inside unvoiced closures so
     in-tune syllables and consonants stay 100% bit-exact raw with zero mid-vowel phase cancellation).
   - Dual non-worsening `[PSOLA-REVERT]` guard (verifies reference pitch improvement, F-major scale
     non-degradation, and HNR preservation -> 0 worse-pitch clips).
3. Exports a relative-path Adobe Audition 26.3 `.sesx` session (`au_project/<song>.sesx`).
4. Renders the full-cast stereo master (`output/full_cast_mix_v2.wav`):
   - Same-sentence phrase-group ITU-R BS.1770 K-weighted loudness calibration + 60% (`±4.0 dB` cap) of
     the original reference's phrase-level loudness contour grouped by concurrent lead voice count.
   - Decouples parenthesized backing shouts (`合いの手`) from lead vocal concurrency (`nv_lead`), matching
     original backing call-and-response vitality without ducking solo hand-offs.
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

# Song-specific presets (`tokyo_winter`). Pass custom structures to `run_psola_tuning` / `mix_cast_v23` for other songs.
TOKYO_WINTER_SPOKEN_RANGES: list[tuple[float, float]] = [
    (6.70, 46.0),      # Intro female reply + Verse 1A + Verse 1B dialogue (0:02-0:05.62 pitched intro call exempted)
    (108.38, 134.1),   # Verse 2 dialogue after 1:45-1:48 semi-sung couplet (`新年ですね` / `そうバレンタイン`)
    (145.4, 146.92),   # Spoken `ねぇ` / `ねぇ` before sung `触れてたいよ`
]

TOKYO_WINTER_BACKING_WINDOWS: list[tuple[float, float]] = [
    (63.90, 65.00), (67.45, 68.75), (74.75, 75.55),
    (151.95, 152.90), (155.40, 156.75),
    (210.35, 211.50), (214.05, 215.35), (221.35, 222.20),
]

# Clip-internal raw-preservation cutoffs: (voice, t0_min, t0_max, tune_up_to_bgm_s)
# Keeps trailing spoken/shouted words inside mixed clips (`0:05.7 なんて…`, `1:13.1 Bye！`) 100% bit-exact raw.
TOKYO_WINTER_PARTIAL_RAW_TAILS: list[tuple[str, float, float, float]] = [
    ("camus", 0.0, 6.65, 5.62),
    ("cecil", 71.5, 72.0, 73.02),
]

# Post-chorus male solo hand-off rules: (t0_s, t1_s, extra_gain_db, eq_2k5_cut_db)
TOKYO_WINTER_HANDOFF_RULES: list[tuple[float, float, float, float]] = [
    (68.0, 75.6, +0.8, 0.0),
    (156.0, 163.5, +0.6, -1.6),
]

# Per-clip surgical formant/timbre EQ rules: (voice, label_substr, t0_s, t1_s, [(fc_hz, gain_db, Q), ...])
TOKYO_WINTER_TIMBRE_EQ_RULES: list[tuple[str, str, float, float, list[tuple[float, float, float]]]] = [
    ("cecil", "やなことは", 71.5, 74.0, [(380.0, -2.6, 1.1), (1250.0, +1.8, 0.9), (3100.0, -1.4, 1.0)]),
]

# Backing shout (`合いの手`) gain trims relative to phrase-leveled base (compensating missing chorus contour)
TOKYO_WINTER_BACKING_GAINS: list[tuple[str, float]] = [
    ("Party Knight", +0.2),
    ("Fooooo", +1.6),
    ("", +1.0),  # default for `(Foo!Foo!)`
]

# Embedded female chorus echo ad-lib lift windows: (t0_s, t1_s, boost_db) for `(Oh_Oh_)` and `(Uh_Uh_)`
TOKYO_WINTER_ADLIB_LIFTS: list[tuple[float, float, float]] = [
    (81.25, 82.75, +1.6),
    (169.25, 170.75, +1.6),
    (227.85, 229.35, +1.6),
]

TOKYO_WINTER_ONSET_BOOST: dict[str, float] = {"YEAH_YEAH_YEAH": 1.8}

F_MAJOR_PCS = np.array([0.0, 2.0, 4.0, 5.0, 7.0, 9.0, 10.0], dtype=np.float64)

BASE_PAN = {
    "honoka": -0.22,
    "kotori": 0.0,
    "umi": +0.22,
    "otoya": -0.22,
    "cecil": 0.0,
    "camus": +0.22,
}


def is_spoken_dialogue(t0: float, t1: float, lbl: str, spoken_ranges: list[tuple[float, float]]) -> bool:
    mid = 0.5 * (t0 + t1)
    if any(a <= mid <= b for a, b in spoken_ranges):
        return True
    if ("合いの手" in lbl) or ("YEAH_YEAH_YEAH" in lbl):
        return True
    if ("ねぇ" in lbl) and (t0 > 10.0):
        return True
    return False


def scale_nearest_diff_c(hz_arr: np.ndarray, scale_pcs: np.ndarray = F_MAJOR_PCS) -> np.ndarray:
    midi = 69.0 + 12.0 * np.log2(np.maximum(hz_arr, 1e-6) / 440.0)
    pc = np.mod(midi, 12.0)[:, None]
    d_st = (pc - scale_pcs[None, :] + 6.0) % 12.0 - 6.0
    idx = np.argmin(np.abs(d_st), axis=1)
    return (d_st[np.arange(len(midi)), idx] * 100.0).astype(np.float64)


def despike_f0(f0_arr: np.ndarray, jump_c: float = 55.0) -> np.ndarray:
    """7-frame (70 ms) median despiker on voiced F0 runs to remove 1-3 frame consonant dips/subharmonics."""
    out = f0_arr.copy()
    n = len(out)
    for i in range(3, n - 3):
        if out[i] <= 0:
            continue
        nb = out[i - 3 : i + 4]
        nb_v = nb[nb > 0]
        if len(nb_v) >= 4:
            med = float(np.median(nb_v))
            if med > 0 and abs(1200.0 * np.log2(out[i] / med)) > jump_c:
                out[i] = med
    return out


def clip_hnr_med(seg_y: np.ndarray, fmin_h: float) -> float:
    snd_h = parselmouth.Sound(seg_y.astype(np.float64), sampling_frequency=float(SR))
    harm = snd_h.to_harmonicity_cc(time_step=0.01, minimum_pitch=fmin_h)
    hv = harm.values[harm.values > -40.0]
    return float(np.median(hv)) if len(hv) else 0.0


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
    spoken_ranges: list[tuple[float, float]] | None = None,
    backing_windows: list[tuple[float, float]] | None = None,
    partial_raw_tails: list[tuple[str, float, float, float]] | None = None,
    scale_pcs: np.ndarray = F_MAJOR_PCS,
) -> tuple[dict[str, np.ndarray], int, int]:
    """Return `(tuned_stems, n_corrected, n_reverted)` with voiced-run-coherent bypass & dual revert guard."""
    sp_ranges = TOKYO_WINTER_SPOKEN_RANGES if spoken_ranges is None else spoken_ranges
    bk_wins = TOKYO_WINTER_BACKING_WINDOWS if backing_windows is None else backing_windows
    raw_tails = TOKYO_WINTER_PARTIAL_RAW_TAILS if partial_raw_tails is None else partial_raw_tails

    snd_ref = parselmouth.Sound(ref_voc.astype(np.float64), sampling_frequency=float(SR))
    p_ref_broad = snd_ref.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=750.0)
    p_ref_fem = snd_ref.to_pitch_ac(time_step=0.01, pitch_floor=165.0, pitch_ceiling=780.0)
    p_ref_male = snd_ref.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=420.0)
    p_ref_mlow = snd_ref.to_pitch_ac(time_step=0.01, pitch_floor=75.0, pitch_ceiling=360.0)

    t_ref_broad = p_ref_broad.xs()
    f0_ref_broad = despike_f0(p_ref_broad.selected_array["frequency"])
    t_ref_fem = p_ref_fem.xs()
    f0_ref_fem = despike_f0(p_ref_fem.selected_array["frequency"])
    t_ref_male = p_ref_male.xs()
    f0_ref_male = p_ref_male.selected_array["frequency"].copy()
    f0_ref_mlow = p_ref_mlow.selected_array["frequency"]
    n_ml = min(len(f0_ref_male), len(f0_ref_mlow))
    for ba, bb in bk_wins:
        bm = (t_ref_male[:n_ml] >= ba) & (t_ref_male[:n_ml] <= bb)
        f0_ref_male[:n_ml][bm] = f0_ref_mlow[:n_ml][bm]
    f0_ref_male = despike_f0(f0_ref_male)

    tuned = {k: v.copy() for k, v in raw_stems.items()}
    n_ok, n_rev = 0, 0

    for idx, c in enumerate(clips, 1):
        vk = c["voice"]
        s0, s1 = int(c["dst_start"]), int(c["dst_end"])
        t0, t1 = s0 / SR, s1 / SR
        dur = t1 - t0
        lbl = c["label"]
        if dur < 0.36 or is_spoken_dialogue(t0, t1, lbl, sp_ranges):
            continue

        is_fem = vk in ("umi", "honoka", "kotori")
        allow_oct_down = (not is_fem) and ("全員" in lbl)
        tail_cut_s: float | None = None
        for r_vk, r_a, r_b, r_cut in raw_tails:
            if vk == r_vk and r_a <= t0 <= r_b:
                tail_cut_s = r_cut
                break

        fmin, fmax = (150.0, 780.0) if is_fem else (75.0, 460.0)
        seg = raw_stems[vk][s0:s1]
        p_seg = parselmouth.Sound(seg.astype(np.float64), sampling_frequency=float(SR)).to_pitch_ac(
            time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax
        )
        ts_local = p_seg.xs()
        f0_seg = despike_f0(p_seg.selected_array["frequency"], jump_c=80.0)

        if is_fem:
            f0_ref_interp = np.interp(t0 + ts_local, t_ref_fem, f0_ref_fem, left=0.0, right=0.0)
        elif allow_oct_down:
            f0_ref_interp = np.interp(t0 + ts_local, t_ref_broad, f0_ref_broad, left=0.0, right=0.0)
        else:
            f0_ref_interp = np.interp(t0 + ts_local, t_ref_male, f0_ref_male, left=0.0, right=0.0)

        n_f = len(ts_local)
        is_scoop = np.zeros(n_f, dtype=bool)
        for i_sc in range(1, n_f - 1):
            fa, fb, fc_v = f0_seg[i_sc - 1], f0_seg[i_sc], f0_seg[i_sc + 1]
            if fa > 0 and fb > 0 and abs(1200.0 * np.log2(fb / fa)) > 38.0:
                is_scoop[i_sc] = True
            elif fb > 0 and fc_v > 0 and abs(1200.0 * np.log2(fc_v / fb)) > 38.0:
                is_scoop[i_sc] = True
            elif fa > 0 and fc_v > 0 and abs(1200.0 * np.log2(fc_v / fa)) > 62.0:
                is_scoop[i_sc] = True

        voiced = (f0_seg > 0) & (f0_ref_interp > 0) & (~is_scoop)
        min_vf = 7 if dur < 0.75 else (12 if dur < 1.6 else 20)
        if int(np.sum(voiced)) < min_vf:
            continue

        f0_ref_eff = f0_ref_interp.copy()
        v_idx_all = np.where(f0_seg > 0)[0]
        if len(v_idx_all) > 0:
            scale_err_seg = np.full(n_f, 999.0)
            scale_err_seg[v_idx_all] = np.abs(scale_nearest_diff_c(f0_seg[v_idx_all], scale_pcs))
            for i_f in v_idx_all:
                if is_scoop[i_f] or f0_ref_interp[i_f] <= 0:
                    continue
                d_direct = 1200.0 * np.log2(f0_seg[i_f] / f0_ref_interp[i_f])
                if allow_oct_down and abs(d_direct + 1200.0) < 160.0:
                    d_direct += 1200.0
                if abs(d_direct) > 42.0 and scale_err_seg[i_f] <= 20.0:
                    w0, w1 = max(0, i_f - 6), min(n_f, i_f + 7)
                    sub_r = f0_ref_interp[w0:w1]
                    cand_v = sub_r[sub_r > 0]
                    if len(cand_v) >= 5:
                        d_cands = 1200.0 * np.log2(f0_seg[i_f] / cand_v)
                        if allow_oct_down:
                            d_cands = np.where(np.abs(d_cands + 1200.0) < 160.0, d_cands + 1200.0, d_cands)
                        close_mask = np.abs(d_cands) <= 22.0
                        if int(np.sum(close_mask)) >= 4:
                            f0_ref_eff[i_f] = float(np.median(cand_v[close_mask]))

        dev_all = np.full(n_f, np.nan)
        raw_d = 1200.0 * np.log2(f0_seg[voiced] / f0_ref_eff[voiced])
        if allow_oct_down:
            raw_d = np.where(np.abs(raw_d + 1200.0) < 160.0, raw_d + 1200.0, raw_d)
        dev_all[voiced] = raw_d
        valid_mask = np.isfinite(dev_all) & (np.abs(dev_all) < 165.0)
        if tail_cut_s is not None:
            valid_mask &= ((t0 + ts_local) <= tail_cut_s)
        if int(np.sum(valid_mask)) < min_vf:
            continue

        vals = dev_all[valid_mask]
        med_before = float(np.median(vals))
        med_abs_before = float(np.median(np.abs(vals)))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        sub_meds = [
            float(np.median(dev_all[j : j + 50][valid_mask[j : j + 50]]))
            for j in range(0, max(1, len(dev_all) - 25), 25)
            if int(np.sum(valid_mask[j : j + 50])) >= 10
        ]
        worst_before = max(sub_meds, key=abs) if sub_meds else med_before

        is_rapid_gliss = (159.0 <= t0 <= 162.5) and (vk in ("cecil", "camus"))
        is_intro_call = (t0 < 6.65) and (vk == "camus")
        is_semi_couplet = (104.75 <= t0) and (t1 <= 108.40)
        is_c1_solo_lead = (68.0 <= t0 <= 71.8) and (vk == "otoya")
        is_special = is_rapid_gliss or is_intro_call or is_semi_couplet or is_c1_solo_lead

        needs_tune = (
            (abs(med_before) >= 22.0)
            or (abs(med_before) >= 12.0 and abs(worst_before) >= 42.0)
            or (med_abs_before >= 28.0 and abs(worst_before) >= 45.0)
        )
        if not is_special and ((not needs_tune) or iqr > 155.0):
            continue

        sm_frames = 25 if is_c1_solo_lead else (35 if (is_rapid_gliss or is_intro_call or is_semi_couplet) else 45)
        cap_c = 125.0 if (is_rapid_gliss or is_intro_call) else (110.0 if is_c1_solo_lead else (95.0 if is_semi_couplet else 90.0))
        strength = 0.94 if (is_rapid_gliss or is_c1_solo_lead) else (0.88 if is_intro_call else (0.84 if is_semi_couplet else 0.88))

        note_corr = np.full(n_f, np.nan, dtype=np.float64)
        seg_starts = [0]
        for i_f in range(1, n_f):
            f_prev, f_cur = f0_ref_eff[i_f - 1], f0_ref_eff[i_f]
            if (f_prev <= 0) != (f_cur <= 0):
                seg_starts.append(i_f)
            elif f_prev > 0 and f_cur > 0 and abs(1200.0 * np.log2(f_cur / f_prev)) > 48.0:
                seg_starts.append(i_f)
        seg_starts.append(n_f)

        for s_i in range(len(seg_starts) - 1):
            a_f, b_f = seg_starts[s_i], seg_starts[s_i + 1]
            if f0_ref_eff[a_f] <= 0:
                continue
            if tail_cut_s is not None and (t0 + ts_local[a_f]) > tail_cut_s + 0.02:
                note_corr[a_f:b_f] = 0.0
                continue
            has_next_voiced = (b_f < n_f) and (f0_ref_eff[min(n_f - 1, b_f)] > 0)
            er_l = 6 if s_i == 0 or f0_ref_eff[max(0, a_f - 1)] <= 0 else 3
            er_r = 6 if has_next_voiced else 2
            ia_f = min(b_f, a_f + er_l) if (b_f - a_f) > (er_l + er_r + 4) else a_f
            ib_f = max(ia_f, b_f - er_r) if (b_f - a_f) > (er_l + er_r + 4) else b_f
            if (b_f - a_f) < 4 and not is_special:
                continue
            core_valid = np.where(valid_mask[ia_f:ib_f])[0] + ia_f
            loc_valid = core_valid if len(core_valid) >= 3 else (np.where(valid_mask[a_f:b_f])[0] + a_f)
            if len(loc_valid) < (2 if is_special else 3):
                continue
            note_devs = dev_all[loc_valid]
            note_med = float(np.median(note_devs))
            note_p80_abs = float(np.percentile(np.abs(note_devs), 80))
            if len(loc_valid) >= 3 and abs(note_med) < 18.0 and note_p80_abs < 26.0 and not is_rapid_gliss:
                note_corr[a_f:b_f] = 0.0
                continue
            loc_grid = np.arange(a_f, b_f)
            if len(loc_grid) == 0:
                continue
            loc_curve = np.interp(loc_grid, loc_valid, note_devs)
            w_len = min(sm_frames, max(3, len(loc_grid) // 2 * 2 + 1))
            if w_len >= 5:
                k_loc = np.hanning(w_len)
                k_loc /= k_loc.sum()
                loc_sm = np.convolve(np.pad(loc_curve, w_len // 2, mode="edge"), k_loc, mode="valid")[: len(loc_grid)]
            else:
                loc_sm = loc_curve
            c_raw = np.clip(-strength * loc_sm, -cap_c, cap_c)
            is_bipolar = (float(np.min(note_devs)) < -24.0) and (float(np.max(note_devs)) > 24.0)
            if not is_bipolar:
                if note_med < 0:
                    c_raw = np.clip(c_raw, 0.0, cap_c)
                    for j_loc in loc_valid:
                        if a_f <= j_loc < b_f and dev_all[j_loc] > 5.0:
                            c_raw[j_loc - a_f] = 0.0
                elif note_med > 0:
                    c_raw = np.clip(c_raw, -cap_c, 0.0)
                    for j_loc in loc_valid:
                        if a_f <= j_loc < b_f and dev_all[j_loc] < -5.0:
                            c_raw[j_loc - a_f] = 0.0
            note_corr[a_f:b_f] = c_raw
            if has_next_voiced and ib_f < b_f:
                f_cur_med = float(np.median(f0_ref_eff[ia_f:ib_f])) if ib_f > ia_f else f0_ref_eff[a_f]
                nb_end = min(n_f, b_f + 12)
                vf_nxt = f0_ref_eff[b_f:nb_end]
                vf_nxt = vf_nxt[vf_nxt > 0]
                if len(vf_nxt) > 0 and f_cur_med > 0:
                    f_nxt_med = float(np.median(vf_nxt))
                    for j_tr in range(ib_f, b_f):
                        if f0_seg[j_tr] > 0 and abs(1200.0 * np.log2(f0_seg[j_tr] / f_nxt_med)) < abs(1200.0 * np.log2(f0_seg[j_tr] / f_cur_med)):
                            note_corr[j_tr] = 0.0

        fin_idx = np.where(np.isfinite(note_corr))[0]
        if len(fin_idx) < 4 or float(np.max(np.abs(note_corr[fin_idx]))) < 3.0:
            continue

        corr_filled = np.where(np.isfinite(note_corr), note_corr, 0.0)
        for g_i in range(len(fin_idx) - 1):
            i_a, i_b = int(fin_idx[g_i]), int(fin_idx[g_i + 1])
            if 1 < (i_b - i_a) <= 4 and np.all(f0_seg[i_a : i_b + 1] > 0) and not np.any(is_scoop[i_a : i_b + 1]):
                corr_filled[i_a : i_b + 1] = np.linspace(note_corr[i_a], note_corr[i_b], i_b - i_a + 1)
        if tail_cut_s is not None:
            corr_filled[(t0 + ts_local) > tail_cut_s + 0.02] = 0.0
        k_trans = np.hanning(7)
        k_trans /= k_trans.sum()
        corr_c = np.convolve(np.pad(corr_filled, 3, mode="edge"), k_trans, mode="valid").astype(np.float64)

        vf_clip = f0_seg[f0_seg > 0]
        fmin_man = max(fmin, float(np.percentile(vf_clip, 5)) * 0.72)
        fmax_man = min(fmax, float(np.percentile(vf_clip, 95)) * 1.38)
        if fmax_man <= fmin_man + 40.0:
            fmin_man, fmax_man = fmin, fmax

        shifted = psola_shift_curve(seg, ts_local, corr_c, fmin_man, fmax_man)
        kk = min(len(shifted), len(seg))

        v_run_mask = (f0_seg > 0).copy()
        for i_vr in range(1, n_f - 1):
            if not v_run_mask[i_vr] and v_run_mask[i_vr - 1] and v_run_mask[i_vr + 1]:
                v_run_mask[i_vr] = True
        w_frame = np.zeros(n_f, dtype=np.float64)
        i_vr = 0
        while i_vr < n_f:
            if v_run_mask[i_vr]:
                j_vr = i_vr
                while j_vr < n_f and v_run_mask[j_vr]:
                    j_vr += 1
                if float(np.max(np.abs(corr_c[i_vr:j_vr]))) >= 5.0:
                    w_frame[max(0, i_vr - 2) : min(n_f, j_vr + 2)] = 1.0
                i_vr = j_vr
            else:
                i_vr += 1
        if tail_cut_s is not None:
            w_frame[(t0 + ts_local) > tail_cut_s + 0.03] = 0.0

        t_samp = np.arange(kk, dtype=np.float64) / float(SR)
        w_act = np.interp(t_samp, ts_local, w_frame, left=0.0, right=0.0).astype(np.float32)
        sm_n = int(0.014 * SR) | 1
        k_sm = np.hanning(sm_n).astype(np.float32)
        k_sm /= k_sm.sum()
        w_act = np.convolve(np.pad(w_act, sm_n // 2, mode="edge"), k_sm, mode="valid")[:kk]

        w_edge = np.ones(kk, dtype=np.float32)
        xf = min(int(0.018 * SR), kk // 4)
        if xf > 1:
            w_edge[:xf] = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            w_edge[-xf:] = np.linspace(1.0, 0.0, xf, dtype=np.float32)
        w_mix = w_act * w_edge
        if float(np.max(w_mix)) < 0.05:
            continue
        out_seg = seg[:kk] * (1.0 - w_mix) + shifted[:kk] * w_mix

        p_after = parselmouth.Sound(out_seg.astype(np.float64), sampling_frequency=float(SR)).to_pitch_ac(
            time_step=0.01, pitch_floor=fmin, pitch_ceiling=fmax
        ).selected_array["frequency"]
        na = min(len(p_after), len(f0_ref_eff), len(valid_mask))
        ma = (p_after[:na] > 0) & valid_mask[:na]
        if int(np.sum(ma)) < 4:
            continue
        da = 1200.0 * np.log2(p_after[:na][ma] / f0_ref_eff[:na][ma])
        if allow_oct_down:
            da = np.where(np.abs(da + 1200.0) < 165.0, da + 1200.0, da)
        da = da[np.abs(da) < 165.0]
        if len(da) == 0:
            continue
        med_after = float(np.median(da))
        med_abs_after = float(np.median(np.abs(da)))
        med_abs_bef_sub = float(np.median(np.abs(dev_all[:na][ma])))
        sc_bef = float(np.median(np.abs(scale_nearest_diff_c(f0_seg[:na][ma], scale_pcs))))
        sc_aft = float(np.median(np.abs(scale_nearest_diff_c(p_after[:na][ma], scale_pcs))))
        hnr_b = clip_hnr_med(seg[:kk], fmin)
        hnr_a = clip_hnr_med(out_seg, fmin)

        p_broad_chk = np.interp(t0 + ts_local[:na], t_ref_broad, f0_ref_broad, left=0.0, right=0.0)
        mb_br = (f0_seg[:na] > 0) & (p_after[:na] > 0) & (p_broad_chk > 0)
        broad_ok = True
        if int(np.sum(mb_br)) >= 8:
            db_br = 1200.0 * np.log2(f0_seg[:na][mb_br] / p_broad_chk[mb_br])
            da_br = 1200.0 * np.log2(p_after[:na][mb_br] / p_broad_chk[mb_br])
            if allow_oct_down:
                db_br = np.where(np.abs(db_br + 1200.0) < 160.0, db_br + 1200.0, db_br)
                da_br = np.where(np.abs(da_br + 1200.0) < 160.0, da_br + 1200.0, da_br)
            kb_br = np.abs(db_br) < 160.0
            ka_br = np.abs(da_br) < 160.0
            if int(np.sum(kb_br)) >= 6 and int(np.sum(ka_br)) >= 6:
                broad_ok = abs(float(np.median(da_br[ka_br]))) <= abs(float(np.median(db_br[kb_br]))) + 0.1

        improved_ref = (
            broad_ok
            and (abs(med_after) <= abs(med_before) + 0.1)
            and (
                (abs(med_after) <= abs(med_before) - 2.5)
                or (med_abs_after <= med_abs_bef_sub - 3.5)
                or (is_intro_call and sc_aft <= sc_bef - 4.0)
            )
        )
        scale_ok = sc_aft <= sc_bef + 2.0
        hnr_ok = (hnr_a - hnr_b) >= (-1.90 if is_rapid_gliss else -1.75)
        if (not improved_ref) or (not scale_ok) or (not hnr_ok):
            n_rev += 1
            print(f"  [PSOLA-REVERT] #{idx:03d} {int(t0//60)}:{t0%60:05.2f} {vk:6s} | {med_before:+6.1f}c -> {med_after:+5.1f}c | {lbl}")
            continue

        tuned[vk][s0 : s0 + kk] = out_seg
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
    timbre_eq_rules: list[tuple[str, str, float, float, list[tuple[float, float, float]]]] | None = None,
    backing_gains: list[tuple[str, float]] | None = None,
    adlib_lifts: list[tuple[float, float, float]] | None = None,
    onset_boost: dict[str, float] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Render full-cast stereo master with K-weighted contour leveling & decoupled backing sub-bus."""
    trims = char_trim_db or DEFAULT_CHAR_TRIM_DB
    rules = TOKYO_WINTER_HANDOFF_RULES if handoff_rules is None else handoff_rules
    eq_rules = TOKYO_WINTER_TIMBRE_EQ_RULES if timbre_eq_rules is None else timbre_eq_rules
    bk_gains = TOKYO_WINTER_BACKING_GAINS if backing_gains is None else backing_gains
    ad_lifts = TOKYO_WINTER_ADLIB_LIFTS if adlib_lifts is None else adlib_lifts
    boosts = TOKYO_WINTER_ONSET_BOOST if onset_boost is None else onset_boost
    L_bgm = len(bgm_raw)
    bgm_kw_r = _arms(kw_filter_1d(bgm_raw.mean(1)))
    target_kw = bgm_kw_r * (10 ** (-5.2 / 20.0))
    target_kw_db = 20.0 * np.log10(target_kw)

    def group_same_phrase(vc_sorted: list[dict]) -> list[list[dict]]:
        groups: list[list[dict]] = []
        for c in vc_sorted:
            if groups:
                p = groups[-1][-1]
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

                for eq_vk, eq_sub, eq_t0, eq_t1, bands in eq_rules:
                    if vk == eq_vk and (not eq_sub or eq_sub in c["label"]) and eq_t0 <= t_mid <= eq_t1:
                        for fc_b, g_b, q_b in bands:
                            seg = _peaking(seg[:, None], fc_b, g_b, Q=q_b)[:, 0]

                if "合いの手" in c["label"]:
                    bk_trim = next((gb for sub_k, gb in bk_gains if sub_k in c["label"]), 0.0)
                    back_buf[s0:s1] += seg * (10.0 ** ((g_db + bk_trim) / 20.0))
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

        if vk in ("honoka", "kotori", "umi"):
            for ad_a, ad_b, ad_db in ad_lifts:
                ia_ad, ib_ad = int(ad_a * SR), min(L_bgm, int(ad_b * SR))
                if ib_ad > ia_ad + 4000:
                    env_ad = np.full(ib_ad - ia_ad, 10.0 ** (ad_db / 20.0), dtype=np.float32)
                    r_n = min(int(0.06 * SR), (ib_ad - ia_ad) // 4)
                    env_ad[:r_n] = np.linspace(1.0, env_ad[r_n], r_n, dtype=np.float32)
                    env_ad[-r_n:] = np.linspace(env_ad[r_n], 1.0, r_n, dtype=np.float32)
                    lead_buf[ia_ad:ib_ad] *= env_ad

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
    ap = argparse.ArgumentParser(description="Surgical PSOLA pitch correction + K-weighted contour cast mixer (v2.6)")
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

    tuned_stems, n_ok, n_rev = run_psola_tuning(plan["clips"], raw_stems, ref_voc)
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
