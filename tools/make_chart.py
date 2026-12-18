#!/usr/bin/env python3
"""音源を解析して音ゲー用の譜面JSONを作る（歌に合わせる版）。

使い方:
  1) 歌声を分離する（ノーツのタイミング検出用。初回はモデルをダウンロード）
     audio-separator 曲.wav -m Kim_Vocal_2.onnx --output_format WAV --single_stem Vocals
  2) 譜面を作る
     python3 tools/make_chart.py 曲.m4a 出力.json --vocals 曲_(Vocals)_Kim_Vocal_2.wav \
         [--title 曲名] [--click-preview 確認用.wav --preview-diff NORMAL]

考え方:
  - 歌がある所は、歌声の一音一音（立ち上がり）にノーツを置く
  - 歌がない所（前奏・間奏・後奏）は、楽器の音（主に拍の頭）にノーツを置く
  - 歌の最初の一音と、曲の最初のはっきりした音には必ずノーツを置く
  - 長く伸ばして歌う所は長押しノーツにする
  - タイミングは曲のテンポの16分の格子に揃え、難易度はノーツ同士の最小間隔で分ける
    （EASY=1拍、NORMAL=8分、HARD=16分。歌のシンコペーションも崩さない）
  - レーン（1〜5）は楽器で固定せず、押しやすさと歌の音の高さの動きで割り当てる
"""
import argparse
import json
import subprocess

import numpy as np
import librosa

SR = 22050
HOP = 256  # 約11.6ms

DIFFS = {
    # sub: 1拍の分割数 / v_keep: 歌の音のうち使う割合（強い順） / v_gap: 歌ノーツの最小間隔[格子数]
    # i_keep・i_gap: 歌のない所の楽器ノーツ / i_pos: 楽器ノーツに使う拍内の位置 / hold_beats: 長押しにする最短の長さ[拍]
    "EASY":   dict(sub=4, v_keep=0.55, v_gap=4, i_keep=0.6, i_gap=8, i_pos={0}, hold_beats=1.5, chord=False),
    "NORMAL": dict(sub=4, v_keep=0.85, v_gap=2, i_keep=0.7, i_gap=4, i_pos={0}, hold_beats=1.0, chord=False),
    "HARD":   dict(sub=4, v_keep=1.00, v_gap=1, i_keep=0.8, i_gap=2, i_pos={0, 2}, hold_beats=1.0, chord=True),
}
# 拍の中の位置ごとの重み（0=頭, 2=8分の裏, 1・3=16分）。歌はシンコペーションがあるので弱めに
V_POS = {0: 1.2, 2: 1.0, 1: 0.85, 3: 0.85}
PRIORITY = {"vocal": 0, "inst": 1}


def load_mono(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def peaks_with_rank(env, wait_s=0.08):
    """立ち上がりの強さのピークと、その中での順位（0〜1、1が最強）。"""
    pk = librosa.util.peak_pick(env, pre_max=3, post_max=3, pre_avg=10, post_avg=10,
                                delta=0.02, wait=max(1, int(wait_s * SR / HOP)))
    if len(pk) == 0:
        return pk, np.array([])
    vals = env[pk]
    rank = (np.argsort(np.argsort(vals)) + 1) / len(vals)
    return pk, rank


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
    ap.add_argument("--vocals", required=True, help="分離した歌声のWAV")
    ap.add_argument("--title", default="")
    ap.add_argument("--click-preview", default=None, help="クリック音を重ねた確認用WAV")
    ap.add_argument("--preview-diff", default="NORMAL")
    ap.add_argument("--lyrics-timing", default=None,
                    help="tools/lyric_timing.py の出力。歌詞の一音ごとの時刻で歌のノーツを置く")
    args = ap.parse_args()

    y = load_mono(args.audio)
    v = load_mono(args.vocals)
    n = min(len(y), len(v))
    y, v = y[:n], v[:n]
    duration = n / SR

    # 1) テンポの格子（一定テンポが合えばそれを使う）
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    beats_t = librosa.frames_to_time(beat_frames, sr=SR, hop_length=HOP)
    fit_bpm, phase, ratio = fit_constant_tempo(y, tempo)
    tempo_mode = "tracked"
    if ratio >= 2.0:
        tempo = round(float(fit_bpm), 2)
        beats_t = np.arange(phase, duration, 60.0 / tempo)
        tempo_mode = "constant"
    beat_len = 60.0 / tempo

    # 2) 歌のある区間（歌声の音量が一定以上の所を0.5秒でならし、1秒以上続く区間）
    v_rms = librosa.feature.rms(y=v, hop_length=HOP)[0]
    v_db = 20 * np.log10(v_rms + 1e-9)
    nf = len(v_rms)
    times = librosa.frames_to_time(np.arange(nf), sr=SR, hop_length=HOP)
    win = max(1, int(0.5 * SR / HOP))
    active = np.convolve((v_db > np.percentile(v_db, 40)).astype(float), np.ones(win) / win, "same") > 0.5
    # 1秒未満の区間は捨てる
    lab = np.zeros(nf, bool)
    i = 0
    while i < nf:
        if active[i]:
            j = i
            while j < nf and active[j]:
                j += 1
            if times[min(j, nf - 1)] - times[i] >= 1.0:
                lab[i:j] = True
            i = j
        else:
            i += 1
    vocal_on = lab
    near_vocal = np.convolve(vocal_on.astype(float), np.ones(win), "same") > 0  # 歌の前後0.25秒も歌扱い

    # 3) 歌の一音一音の立ち上がり
    v_env = librosa.onset.onset_strength(y=v, sr=SR, hop_length=HOP)[:nf]
    v_env = v_env / (v_env.max() + 1e-9)
    v_pk, v_rank = peaks_with_rank(v_env, wait_s=0.07)
    loud_v = np.percentile(v_db, 95)
    keep = [k for k in range(len(v_pk)) if vocal_on[v_pk[k]] and v_db[v_pk[k]] > loud_v - 30]
    v_pk, v_rank = v_pk[keep], v_rank[keep]
    line_starts = set()
    if args.lyrics_timing:
        # 歌詞の一音（モーラ）を歌のノーツ候補にする。歌のある区間も歌詞の行から決める
        lt = json.load(open(args.lyrics_timing, encoding="utf-8"))
        mora_t, line_first = [], []
        vocal_on = np.zeros(nf, bool)
        for L in lt["lines"]:
            ms = [m["t"] for m in L["morae"]]
            if not ms:
                continue
            line_first.append(ms[0])
            mora_t.extend(ms)
            a = np.searchsorted(times, ms[0] - 0.05)
            b = np.searchsorted(times, ms[-1] + 0.6)   # 最後の音の伸ばしも歌扱い
            vocal_on[a:b] = True
        mora_t = np.array(sorted(set(mora_t)))
        v_pk = np.clip(np.searchsorted(times, mora_t), 0, nf - 1)
        # 強さ：その音の歌声の立ち上がりの強さの順位。行の最初の音は最強扱い
        st = np.array([v_env[max(f - 2, 0):f + 3].max() for f in v_pk])
        v_rank = (np.argsort(np.argsort(st)) + 1) / len(st)
        line_starts = {int(np.clip(np.searchsorted(times, t), 0, nf - 1)) for t in line_first}
        v_rank = np.array([1.0 if f in line_starts else r for f, r in zip(v_pk, v_rank)])
        near_vocal = np.convolve(vocal_on.astype(float), np.ones(win), "same") > 0
    # 歌の高さ（レーンの左右の動きに使う）
    f0, _, _ = librosa.pyin(v, fmin=120, fmax=1100, sr=SR, hop_length=HOP * 2, frame_length=2048)
    f0_t = librosa.frames_to_time(np.arange(len(f0)), sr=SR, hop_length=HOP * 2)
    def pitch_at(t):
        i0, i1 = np.searchsorted(f0_t, t), np.searchsorted(f0_t, t + 0.12)
        seg = f0[i0:i1 + 1]
        seg = seg[~np.isnan(seg)]
        return float(np.median(seg)) if len(seg) else np.nan

    # 4) 歌のない所の楽器の立ち上がり（打楽器成分）
    D = librosa.stft(y, hop_length=HOP, n_fft=2048)
    _, P = librosa.decompose.hpss(D, margin=2.0)
    i_env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(np.abs(P), ref=np.max),
                                         sr=SR, hop_length=HOP)[:nf]
    i_env = i_env / (i_env.max() + 1e-9)
    i_pk, i_rank = peaks_with_rank(i_env, wait_s=0.08)
    keep = [k for k in range(len(i_pk)) if not near_vocal[i_pk[k]]]
    i_pk, i_rank = i_pk[keep], i_rank[keep]

    # 5) 必ず入れる音：歌の最初の一音・曲の最初のはっきりした音
    m_rms = librosa.feature.rms(y=y, hop_length=HOP)[0][:nf]
    m_db = 20 * np.log10(m_rms + 1e-9)
    m_env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)[:nf]
    m_pk = librosa.onset.onset_detect(onset_envelope=m_env, sr=SR, hop_length=HOP)
    loud_m = np.percentile(m_db, 95)
    first_strong = next((times[f] for f in m_pk if m_db[min(f + 2, nf - 1)] > loud_m - 15), None)
    forced = [t for t in [times[v_pk[0]] if len(v_pk) else None, first_strong] if t is not None]
    if args.lyrics_timing:
        forced += [times[f] for f in sorted(line_starts)]  # 歌詞の各行の最初の音も必ず入れる

    # 6) 長押しの終わり：歌声の音量が立ち上がり直後の40%を下回るか、次の歌の立ち上がりまで
    if args.lyrics_timing:
        all_v_on = times[v_pk]  # 歌詞の次の音で長押しを切る
    else:
        all_v_on = times[v_pk[v_rank > 0.35]]  # 弱い揺れ（ビブラートなど）では長押しを切らない
    def sustain_end(f):
        peak = v_rms[f:f + 8].max()
        g = f + 8
        while g < nf and v_rms[g] > peak * 0.3 and vocal_on[g]:
            g += 1
        nxt = all_v_on[all_v_on > times[f] + 0.05]
        end = times[min(g, nf - 1)]
        return min(end, nxt[0]) if len(nxt) else end

    def snap(grid, step, t, tol=0.35, cap=0.06):
        gi = int(np.argmin(np.abs(grid - t)))
        d = abs(grid[gi] - t)
        return (gi, d / step) if d <= min(tol * step, cap) else (None, None)

    charts = {}
    for name, cfg in DIFFS.items():
        sub = cfg["sub"]
        grid = build_grid(beats_t, sub, duration)
        step = beat_len / sub
        def pos_of(gi):
            return int(round((((grid[gi] - beats_t[0]) / beat_len) % 1.0) * 4)) % 4

        chosen = {}  # 格子番号 -> ノーツ
        def free(gi, gap):
            return all((gi + d) not in chosen for d in range(-gap + 1, gap))

        # 必ず入れる音：どの難易度でも16分の格子で正確な時刻に置く
        fine = build_grid(beats_t, 4, duration)
        for t in forced:
            ft = float(fine[int(np.argmin(np.abs(fine - t)))])
            gi = int(np.argmin(np.abs(grid - ft)))
            if gi not in chosen:
                f = int(np.argmin(np.abs(times - t)))
                src = "vocal" if vocal_on[f] else "inst"
                chosen[gi] = {"gi": gi, "src": src, "frame": f, "t": ft}

        # 歌：強い順に、最小間隔を守って選ぶ
        cand = []
        for f, r in zip(v_pk, v_rank):
            gi, d = snap(grid, step, times[f])
            if gi is None:
                continue
            cand.append((r * V_POS[pos_of(gi)] * (1 - d), gi, f))
        cand.sort(reverse=True)
        n_keep = int(len(cand) * cfg["v_keep"])
        for sc, gi, f in cand[:n_keep]:
            if gi in chosen or not free(gi, cfg["v_gap"]):
                continue
            chosen[gi] = {"gi": gi, "src": "vocal", "frame": int(f)}

        # 歌のない所：楽器の音（決めた拍内の位置だけ）
        cand = []
        for f, r in zip(i_pk, i_rank):
            gi, d = snap(grid, step, times[f])
            if gi is None or pos_of(gi) not in cfg["i_pos"]:
                continue
            cand.append((r * (1 - d), gi, f))
        cand.sort(reverse=True)
        n_keep = int(len(cand) * cfg["i_keep"])
        for sc, gi, f in cand[:n_keep]:
            if gi in chosen or not free(gi, cfg["i_gap"]):
                continue
            chosen[gi] = {"gi": gi, "src": "inst", "frame": int(f)}

        notes = sorted(chosen.values(), key=lambda n: n["gi"])

        # 長押し（歌のみ）。次のノーツに重ならない長さで、格子に揃える
        out = []
        for k, nt in enumerate(notes):
            t = nt.get("t", float(grid[nt["gi"]]))
            note = {"time_ms": int(round(t * 1000)), "lane": 0, "type": "tap",
                    "_src": nt["src"], "_pitch": pitch_at(t) if nt["src"] == "vocal" else np.nan}
            if nt["src"] == "vocal":
                end = sustain_end(nt["frame"])
                if k + 1 < len(notes):
                    end = min(end, notes[k + 1].get("t", float(grid[notes[k + 1]["gi"]])) - step)
                if end - t >= cfg["hold_beats"] * beat_len:
                    eg = int(np.argmin(np.abs(grid - end)))
                    note["type"] = "hold"
                    note["duration_ms"] = int(round((float(grid[eg]) - t) * 1000))
            out.append(note)

        # HARD：歌の区間の頭（フレーズの始まり）で強い打楽器があれば同時押しを足す
        if cfg["chord"]:
            strong = set()
            for f, r in zip(*peaks_with_rank(i_env)):
                if r > 0.9:
                    gi, _ = snap(grid, step, times[f])
                    if gi is not None and pos_of(gi) == 0:
                        strong.add(gi)
            extra = []
            prev_t = -1e9
            for nt, o in zip(notes, out):
                gap_before = o["time_ms"] / 1000 - prev_t
                if nt["src"] == "vocal" and nt["gi"] in strong and gap_before >= beat_len and o["type"] == "tap":
                    extra.append({"time_ms": o["time_ms"], "lane": 0, "type": "tap", "_src": "inst", "_pitch": np.nan})
                prev_t = o["time_ms"] / 1000
            out = sorted(out + extra, key=lambda o: (o["time_ms"], PRIORITY[o["_src"]]))

        # 歌の高さがない所は直前の値で埋める（レーンの動きに使う）
        last = np.nan
        for o in out:
            if o["_src"] == "vocal":
                if np.isnan(o["_pitch"]):
                    o["_pitch"] = last if not np.isnan(last) else 300.0
                last = o["_pitch"]
        assign_lanes(out, beat_len, seed=len(name))
        charts[name] = out

    src_of = {nm: [o.pop("_src") for o in ns] for nm, ns in charts.items()}
    for ns in charts.values():
        for o in ns:
            o.pop("_pitch")

    data = {
        "title": args.title,
        "bpm": round(tempo, 2),
        "first_beat_ms": int(round(beats_t[0] * 1000)),
        "tempo_mode": tempo_mode,
        "duration_ms": int(round(duration * 1000)),
        "lanes": 5,
        "lane_rule": "レーン1〜5（左から）。歌の高さの動きと押しやすさで振り分け",
        "audio_offset_ms": 0,
        "note_format": "time_ms=押すタイミング（音源の先頭からのミリ秒）, type=tap|hold, hold のみ duration_ms あり",
        "charts": charts,
    }
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=1)

    vocal_ratio = vocal_on.mean() * 100
    print(f"テンポ方式 {tempo_mode} / BPM {tempo:.2f} / 歌の区間 {vocal_ratio:.0f}% / 必ず入れた音 {[round(t, 2) for t in forced]}s")
    for nm, ns in charts.items():
        holds = sum(1 for o in ns if o["type"] == "hold")
        nv = sum(1 for s_ in src_of[nm] if s_ == "vocal")
        print(f"{nm:6s}: {len(ns)}ノーツ（{len(ns)/duration:.2f}/秒）歌{nv} 楽器{len(ns)-nv} 長押し{holds} "
              f"最初 {ns[0]['time_ms']/1000:.2f}s")

    if args.click_preview:
        import soundfile as sf
        ns = charts[args.preview_diff]
        hi = [o["time_ms"] / 1000 for o, s_ in zip(ns, src_of[args.preview_diff]) if s_ == "vocal"]
        lo = [o["time_ms"] / 1000 for o, s_ in zip(ns, src_of[args.preview_diff]) if s_ != "vocal"]
        c1 = librosa.clicks(times=hi, sr=SR, click_freq=2000, length=n)
        c2 = librosa.clicks(times=lo, sr=SR, click_freq=800, length=n)
        mix = y / (np.abs(y).max() + 1e-9) * 0.7 + (c1 + c2) * 0.35
        sf.write(args.click_preview, np.clip(mix, -1, 1), SR)


if __name__ == "__main__":
    main()
