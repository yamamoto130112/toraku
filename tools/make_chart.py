#!/usr/bin/env python3
"""音源を解析して音ゲー用の譜面JSONを作る。

使い方:
  python3 tools/make_chart.py 音源.m4a 出力.json [--title 曲名] [--click-preview 確認用.wav]

タイミングは次の音から検出する:
  バスドラム（打楽器成分の低域 30–150Hz） / 歌（倍音成分の 200–4000Hz）/ スネア・ハイハット（打楽器成分の 1.5kHz 以上）
レーン（1〜5）は楽器で固定せず、押しやすさを優先して割り当てる（assign_lanes）。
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
    # 名前: (格子の細かさ[1拍あたり], 目標ノーツ数/秒, 同時押し最大, 長押しを使うか, ノーツ同士の最小間隔[格子数])
    "EASY": (1, 0.9, 1, False, 1),     # 4分音符だけ。1拍に最大1つ
    "NORMAL": (2, 1.8, 1, True, 1),    # 8分まで。同時押しなし
    "HARD": (4, 3.2, 2, True, 1),      # 16分まで。同時押しは強拍だけ
}
# 格子の位置ごとの重み：拍の頭 > 8分の裏 > 16分（ノリやすさのため拍の頭を強く優先）
POS_WEIGHT = {0: 1.6, 2: 1.0, 1: 0.55, 3: 0.55}  # 1拍を4分割したときの位置
# 音の種類の重み：歌を主に追い、歌のない所をドラムで埋める
SRC_WEIGHT = {"vocal": 1.15, 0: 1.0, 4: 0.85}
PRIORITY = {"vocal": 0, 0: 1, 4: 2}  # 同時刻に多すぎる場合、歌 > バスドラ > スネア の順に残す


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


def assign_lanes(notes, beat_len, seed=0, n_lanes=5):
    """タイミングは変えずに、押しやすさを優先してレーン1〜5を割り当てる。

    - 同じレーンの速い連打（縦連）を避ける
    - 5レーンをなるべく均等に使う
    - 歌は音が上がれば右、下がれば左へ動かす
    - 同時押しは離れたレーンにする
    - 長押し中のレーンには置かない
    - 速い所で端から端への大きな移動を避ける
    """
    rng = np.random.default_rng(seed)
    free_at = [-1.0] * n_lanes      # 長押しが終わる時刻
    last_t = [-1e9] * n_lanes       # そのレーンを最後に押した時刻
    count = [0] * n_lanes
    prev_lane, prev_t = n_lanes // 2, -1e9
    prev_vlane, prev_pitch = None, None
    i = 0
    while i < len(notes):
        j = i
        while j < len(notes) and notes[j]["time_ms"] == notes[i]["time_ms"]:
            j += 1
        group = sorted(notes[i:j], key=lambda n: PRIORITY[n["_src"]])
        t = notes[i]["time_ms"] / 1000
        chosen = []
        for n in group:
            mean = sum(count) / n_lanes
            best, best_cost = None, 1e9
            for L in range(n_lanes):
                if L in chosen or free_at[L] > t - 1e-3:
                    continue
                cost = 0.0
                dt = t - last_t[L]
                if dt < beat_len * 0.5:
                    cost += 6.0
                elif dt < beat_len:
                    cost += 2.0
                cost += 1.5 * (count[L] - mean) / (mean + 1)
                if n["_src"] == "vocal" and prev_vlane is not None:
                    rel = (n["_pitch"] - prev_pitch) / (prev_pitch + 1e-9)
                    d = L - prev_vlane
                    if rel > 0.05 and d <= 0:
                        cost += 1.5
                    elif rel < -0.05 and d >= 0:
                        cost += 1.5
                if t - prev_t < beat_len * 0.5 and abs(L - prev_lane) >= 3:
                    cost += 1.5
                if chosen and abs(L - chosen[0]) < 2:
                    cost += 2.0
                cost += rng.uniform(0, 0.3)
                if cost < best_cost:
                    best, best_cost = L, cost
            if best is None:  # すべて長押し中などで空きがない場合
                best = min((L for L in range(n_lanes) if L not in chosen), key=lambda L: free_at[L])
            n["lane"] = best + 1
            chosen.append(best)
            count[best] += 1
            last_t[best] = t
            if n["type"] == "hold":
                free_at[best] = t + n["duration_ms"] / 1000
            if n["_src"] == "vocal":
                prev_vlane, prev_pitch = best, n["_pitch"]
        prev_lane = chosen[0]
        prev_t = t
        i = j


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
        # 全ての音の種類の候補をまとめて点数を付け、点数の高い順に選ぶ
        scored = []
        for key, cl in cands.items():
            for f, rank, val in cl:
                t = times[f]
                gi = int(np.argmin(np.abs(grid - t)))
                dist = abs(grid[gi] - t) / step           # 格子からのずれ（0〜0.5）
                if dist > 0.3 or abs(grid[gi] - t) > 0.045:
                    continue                               # 格子から外れすぎた音は使わない
                # 1拍の中の位置（0=頭, 2=8分の裏, 1・3=16分）
                frac = ((grid[gi] - beats_t[0]) / beat_len) % 1.0
                pos = int(round(frac * 4)) % 4
                score = (rank * (1.25 if chorus[f] else 0.85) * (1 - dist)
                         * POS_WEIGHT[pos] * SRC_WEIGHT[key])
                scored.append((score, gi, key, f, pos))
        scored.sort(reverse=True)
        quota = int(nps * duration)
        best_at = {}   # 格子番号 -> 選んだノーツのリスト
        taken = 0
        min_strong = np.percentile([x[0] for x in scored], 90) if scored else 0
        for score, gi, key, f, pos in scored:
            if taken >= quota:
                break
            here = best_at.get(gi, [])
            if here:
                # 同時押し：上限内・別の音の種類・拍の頭・十分強い音のときだけ
                if (len(here) >= max_simul or any(h["lane"] == key for h in here)
                        or pos != 0 or score < min_strong):
                    continue
            else:
                # ノーツ同士の最小間隔（どの音の種類でも共通）
                if any((gi + d) in best_at for d in range(-gap + 1, gap) if d != 0):
                    continue
            best_at.setdefault(gi, []).append(
                {"gi": gi, "lane": key, "strength": score, "frame": int(f)})
            taken += 1
        kept = [n for ns in best_at.values() for n in ns]
        kept.sort(key=lambda n: (n["gi"], PRIORITY[n["lane"]]))

        # 4) 長押し：歌ノーツの後、歌の音量が半分以下に落ちるまでが1拍以上なら hold
        out = []
        vocal_times = sorted(n["gi"] for n in kept if n["lane"] == "vocal")
        for n in kept:
            t = float(grid[n["gi"]])
            note = {"time_ms": int(round(t * 1000)), "lane": 0, "type": "tap",
                    "_src": n["lane"], "_pitch": float(centroid[n["frame"]])}
            if use_hold and n["lane"] == "vocal":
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
        assign_lanes(out, beat_len, seed=len(name))
        charts[name] = out

    data = {
        "title": args.title,
        "bpm": round(tempo, 2),
        "first_beat_ms": int(round(beats_t[0] * 1000)),
        "tempo_mode": tempo_mode,
        "duration_ms": int(round(duration * 1000)),
        "lanes": 5,
        "lane_rule": "レーン1〜5（左から）。楽器ではなく押しやすさで振り分け",
        "audio_offset_ms": 0,
        "note_format": "time_ms=押すタイミング（音源の先頭からのミリ秒）, type=tap|hold, hold のみ duration_ms あり",
        "charts": charts,
    }
    src_of = {name: [n.pop("_src") for n in ns] for name, ns in charts.items()}
    for ns in charts.values():
        for n in ns:
            n.pop("_pitch")
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=1)

    print(f"テンポ方式 {tempo_mode} / BPM {tempo:.2f} / 1拍目 {beats_t[0]*1000:.0f}ms / 長さ {duration:.1f}s")
    for name, ns in charts.items():
        holds = sum(1 for n in ns if n["type"] == "hold")
        lanes = np.bincount([n["lane"] for n in ns], minlength=6)[1:].tolist()
        print(f"{name:6s}: {len(ns)}ノーツ（{len(ns)/duration:.2f}/秒, 長押し{holds}）レーン別 {lanes}")

    if args.click_preview:
        import soundfile as sf
        ns = charts["NORMAL"]
        hi = [n["time_ms"] / 1000 for n, sname in zip(ns, src_of["NORMAL"]) if sname == "vocal"]
        lo = [n["time_ms"] / 1000 for n, sname in zip(ns, src_of["NORMAL"]) if sname != "vocal"]
        c1 = librosa.clicks(times=hi, sr=SR, click_freq=2000, length=len(y))
        c2 = librosa.clicks(times=lo, sr=SR, click_freq=800, length=len(y))
        mix = y / (np.abs(y).max() + 1e-9) * 0.7 + (c1 + c2) * 0.35
        sf.write(args.click_preview, np.clip(mix, -1, 1), SR)


if __name__ == "__main__":
    main()
