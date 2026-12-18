#!/usr/bin/env python3
"""音源を解析して音ゲー用の譜面JSONを作る。

使い方:
  python3 tools/make_chart.py 音源.m4a 出力.json [--title 曲名] [--click-preview 確認用.wav]

レーン（5レーン）:
  0 = バスドラム（打楽器成分の低域 30–150Hz）
  1 = 歌（低め） / 2 = 歌（中） / 3 = 歌（高め）  … 倍音成分の 200–4000Hz を歌の代わりに使う
  4 = スネア・ハイハット（打楽器成分の 1.5kHz 以上）
難易度:
  EASY   = 拍の頭（1/4音符）に吸着、強い音だけ
  NORMAL = 1/8 に吸着
  HARD   = 1/16 に吸着
"""
import argparse
import json
import subprocess

import numpy as np
import librosa

SR = 22050
HOP = 256  # 約11.6ms

DIFFS = {
    # 名前: (格子の細かさ[1拍あたり], 目標ノーツ数/秒, 同時押し最大, 長押しを使うか, 同じレーンの最小間隔[格子数])
    "EASY": (1, 2.4, 1, False, 1),
    "NORMAL": (2, 3.5, 2, True, 1),
    "HARD": (4, 6.5, 2, True, 2),
}
# レーンの配分（歌 / バスドラム / スネア・ハイハット）
SHARE = {"vocal": 0.5, 0: 0.3, 4: 0.2}
VOCAL = (1, 2, 3)  # 歌のレーン
PRIORITY = {1: 0, 2: 0, 3: 0, 0: 1, 4: 2}  # 同時刻に多すぎる場合、歌 > バスドラ > スネア の順に残す


def band_env(S_db, freqs, lo, hi):
    """周波数帯を切り出して立ち上がりの強さ（onset envelope）を返す。"""
    idx = (freqs >= lo) & (freqs < hi)
    env = librosa.onset.onset_strength(S=S_db[idx], sr=SR, hop_length=HOP)
    return env / (env.max() + 1e-9)


def fit_constant_tempo(y, approx_bpm):
    """一定テンポの拍の格子を当てはめる（DAWで作られた曲はテンポが一定のことが多い）。

    approx_bpm の前後6%を 0.01BPM 刻みで探し、拍の位置の立ち上がりの強さが最大になる BPM と位相を返す。
    返り値: (bpm, 位相[秒], 一致度/平均の比)
    """
    hop = 64
    oe = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop)
    oe = oe / (oe.max() + 1e-9)
    fr = SR / hop
    best = (0.0, approx_bpm, 0.0)
    for bpm in np.arange(approx_bpm * 0.94, approx_bpm * 1.06, 0.01):
        per = 60 / bpm * fr
        k = np.arange(0, len(oe) / per - 1)
        for ph in np.arange(0, per, 1.0):
            sc = oe[(ph + k * per).astype(int)].mean()
            if sc > best[0]:
                best = (sc, bpm, ph / fr)
    return best[1], best[2], best[0] / (oe.mean() + 1e-9)


def build_grid(beats_t, sub, duration):
    """拍の位置を sub 分割した格子を作る（テンポの揺れにも追従）。"""
    pts = []
    for a, b in zip(beats_t[:-1], beats_t[1:]):
        pts.extend(a + (b - a) * np.arange(sub) / sub)
    step = np.median(np.diff(beats_t))
    # 最初の拍より前・最後の拍より後ろも同じ間隔で延長
    t = beats_t[0] - step / sub
    head = []
    while t >= 0:
        head.append(t)
        t -= step / sub
    t = beats_t[-1]
    tail = []
    while t <= duration:
        tail.append(t)
        t += step / sub
    return np.array(sorted(head) + pts + tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--title", default="")
    ap.add_argument("--click-preview", default=None, help="NORMAL譜面のクリック音を重ねた確認用WAV")
    args = ap.parse_args()

    # m4a などは ffmpeg でモノラルPCMに変換して読む
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", args.audio, "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    y = np.frombuffer(raw, dtype=np.float32).copy()
    duration = len(y) / SR

    # 1) テンポと拍
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    beats_t = librosa.frames_to_time(beat_frames, sr=SR, hop_length=HOP)
    # 一定テンポがよく当てはまるなら、揺れのない格子を使う
    fit_bpm, phase, ratio = fit_constant_tempo(y, tempo)
    tempo_mode = "tracked"
    if ratio >= 2.0:
        tempo = round(float(fit_bpm), 2)
        beats_t = np.arange(phase, duration, 60.0 / tempo)
        tempo_mode = "constant"

    # 2) 倍音成分（歌・メロディ）と打楽器成分に分離
    D = librosa.stft(y, hop_length=HOP, n_fft=2048)
    H, P = librosa.decompose.hpss(D, margin=2.0)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    P_db = librosa.amplitude_to_db(np.abs(P), ref=np.max)
    H_db = librosa.amplitude_to_db(np.abs(H), ref=np.max)

    envs = {
        0: band_env(P_db, freqs, 30, 150),       # バスドラム
        4: band_env(P_db, freqs, 1500, 11000),   # スネア・ハイハット
        "vocal": band_env(H_db, freqs, 200, 4000),
    }
    # 歌の高さ（倍音成分のスペクトル重心）でレーン1/2を振り分ける
    vmask = (freqs >= 200) & (freqs < 4000)
    Hv = np.abs(H[vmask])
    centroid = (freqs[vmask][:, None] * Hv).sum(0) / (Hv.sum(0) + 1e-9)
    # 歌の高さを3等分してレーン1(低)・2(中)・3(高)に振り分ける境目
    c_cuts = np.percentile(centroid, [33.3, 66.7])
    vocal_rms = np.sqrt((Hv ** 2).mean(0))

    # 3) サビ判定：8拍程度で平滑化した音量の上位30%
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    win = max(1, int(8 * 60 / tempo * SR / HOP))
    loud = np.convolve(rms, np.ones(win) / win, mode="same")
    chorus = loud >= np.percentile(loud, 70)

    n_frames = len(rms)
    times = librosa.frames_to_time(np.arange(n_frames), sr=SR, hop_length=HOP)
    beat_len = 60.0 / tempo

    # 各レーンの候補（立ち上がりのピーク）を一度だけ求め、レーン内の順位(0〜1)で強さを比べる
    cands = {}
    for key, env in envs.items():
        env = env[:n_frames]
        peaks = librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=10, post_avg=10,
                                       delta=0.02, wait=int(0.06 * SR / HOP))
        vals = env[peaks]
        ranks = (np.argsort(np.argsort(vals)) + 1) / max(len(vals), 1)
        cands[key] = list(zip(peaks.tolist(), ranks.tolist(), vals.tolist()))

    charts = {}
    for name, (sub, nps, max_simul, use_hold, gap) in DIFFS.items():
        grid = build_grid(beats_t, sub, duration)
        step = beat_len / sub
        notes = {}  # (格子番号, レーン) -> note
        for key, cl in cands.items():
            scored = []
            for f, rank, val in cl:
                t = times[f]
                gi = int(np.argmin(np.abs(grid - t)))
                dist = abs(grid[gi] - t) / step          # 格子からのずれ（0〜0.5）
                if dist > 0.3 or abs(grid[gi] - t) > 0.045:
                    continue                              # 格子から外れすぎた音は使わない
                score = rank * (1.25 if chorus[f] else 0.8) * (1 - dist)
                on_beat = np.min(np.abs(beats_t - grid[gi])) < step * 0.25
                if on_beat:
                    score *= 1.2                          # 拍の頭を優先してリズム感を出す
                lane = (1 + int(np.searchsorted(c_cuts, centroid[f]))) if key == "vocal" else key
                scored.append((score, gi, lane, f, val))
            scored.sort(reverse=True)
            quota = int(SHARE[key] * nps * duration)
            taken = {}
            used = 0
            for score, gi, lane, f, val in scored:
                if used >= quota:
                    break
                # 同じレーン（歌は2レーンまとめて）の間隔を空ける
                lk = "vocal" if key == "vocal" else lane
                occ = taken.setdefault(lk, set())
                if any((gi + d) in occ for d in range(-gap + 1, gap)):
                    continue
                occ.add(gi)
                notes[(gi, lane)] = {"gi": gi, "lane": lane, "strength": score, "frame": int(f)}
                used += 1

        # 同時押しの上限
        by_time = {}
        for n in notes.values():
            by_time.setdefault(n["gi"], []).append(n)
        kept = []
        for gi, ns in by_time.items():
            ns.sort(key=lambda n: (PRIORITY[n["lane"]], -n["strength"]))
            kept.extend(ns[:max_simul])
        kept.sort(key=lambda n: (n["gi"], n["lane"]))

        # 歌レーンが同じ側に4回以上続いたら反対側へ振る
        run_lane, run, flip = None, 0, False
        for n in kept:
            if n["lane"] in VOCAL:
                if n["lane"] == run_lane:
                    run += 1
                    if run >= 3:
                        # 端のレーンなら中央へ、中央なら交互に左右へずらす
                        flip = not flip
                        n["lane"] = 2 if n["lane"] != 2 else (1 if flip else 3)
                        run_lane, run = n["lane"], 0
                else:
                    run_lane, run = n["lane"], 0
        # 振り替えで同時刻・同レーンが重複したら1つにまとめる
        uniq = {}
        for n in kept:
            uniq.setdefault((n["gi"], n["lane"]), n)
        kept = sorted(uniq.values(), key=lambda n: (n["gi"], n["lane"]))

        # 4) 長押し：歌ノーツの後、歌の音量が半分以下に落ちるまでが1拍以上なら hold
        out = []
        vocal_times = sorted(n["gi"] for n in kept if n["lane"] in VOCAL)
        for n in kept:
            t = float(grid[n["gi"]])
            note = {"time_ms": int(round(t * 1000)), "lane": n["lane"], "type": "tap"}
            if use_hold and n["lane"] in VOCAL:
                f0 = n["frame"]
                level = vocal_rms[f0]
                f = f0
                while f + 1 < len(vocal_rms) and vocal_rms[f + 1] > level * 0.5:
                    f += 1
                end_t = times[min(f, n_frames - 1)]
                # 次の歌ノーツより手前で止める
                nxt = [g for g in vocal_times if g > n["gi"]]
                if nxt:
                    end_t = min(end_t, float(grid[nxt[0]]) - beat_len / sub)
                if end_t - t >= beat_len:
                    eg = int(np.argmin(np.abs(grid - end_t)))
                    note["type"] = "hold"
                    note["duration_ms"] = int(round((float(grid[eg]) - t) * 1000))
            out.append(note)
        charts[name] = out

    data = {
        "title": args.title,
        "bpm": round(tempo, 2),
        "first_beat_ms": int(round(beats_t[0] * 1000)),
        "tempo_mode": tempo_mode,
        "duration_ms": int(round(duration * 1000)),
        "lanes": {"0": "バスドラム", "1": "歌（低め）", "2": "歌（中）", "3": "歌（高め）", "4": "スネア・ハイハット"},
        "audio_offset_ms": 0,
        "note_format": "time_ms=押すタイミング（音源の先頭からのミリ秒）, type=tap|hold, hold のみ duration_ms あり",
        "charts": charts,
    }
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=1)

    print(f"テンポ方式 {tempo_mode} / BPM {tempo:.2f} / 1拍目 {beats_t[0]*1000:.0f}ms / 長さ {duration:.1f}s")
    for name, ns in charts.items():
        holds = sum(1 for n in ns if n["type"] == "hold")
        lanes = np.bincount([n["lane"] for n in ns], minlength=5).tolist()
        print(f"{name:6s}: {len(ns)}ノーツ（{len(ns)/duration:.2f}/秒, 長押し{holds}）レーン別 {lanes}")

    if args.click_preview:
        import soundfile as sf
        ns = charts["NORMAL"]
        hi = [n["time_ms"] / 1000 for n in ns if n["lane"] in VOCAL]
        lo = [n["time_ms"] / 1000 for n in ns if n["lane"] in (0, 4)]
        c1 = librosa.clicks(times=hi, sr=SR, click_freq=2000, length=len(y))
        c2 = librosa.clicks(times=lo, sr=SR, click_freq=800, length=len(y))
        mix = y / (np.abs(y).max() + 1e-9) * 0.7 + (c1 + c2) * 0.35
        sf.write(args.click_preview, np.clip(mix, -1, 1), SR)


if __name__ == "__main__":
    main()
