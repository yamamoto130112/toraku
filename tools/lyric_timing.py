#!/usr/bin/env python3
"""歌詞を使って、歌声の一音一音（モーラ）が歌われる時刻を求める。

使い方:
  python3 tools/lyric_timing.py 歌声.wav 歌詞.txt 出力.json [--model medium] [--bpm 160 --first-beat 0.328]

手順:
  1) Whisper（stable-ts）で歌詞の各文字を歌声に時刻合わせ（強制アライメント）
  2) 歌詞を読み（ひらがな）に直し、歌うときの一音（モーラ）に分ける
     - 小さい「ゃゅょぁぃぅぇぉ」は前の音とまとめ、「っ」「ー」は音を増やさない
  3) 行ごとに、歌声の実際の立ち上がり（音量・音程の変化）と16分の格子を候補として、
     Whisperが聞き取った音の間隔に最も合う時刻の並びを選ぶ（動的計画法）
歌詞のかっこ書き（例: (その時に)）は掛け声・コーラスとして印を付ける。
"""
import argparse
import json
import re
import subprocess

import numpy as np
import librosa

SR = 22050
HOP = 128  # 約5.8ms

SMALL = set("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮ")
NO_NOTE = set("っッー")
# 読みの補正（自動の読みが歌と違う語）
READING_FIX = {"射抜": "いぬ", "何で": "なんで", "今更": "いまさら", "掛か": "かか", "≠ME": "のっといこーるみー",
               "for ME": "ふぉーみー", "Ah": "あー", "So": "そー"}


def load_mono(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def to_morae(hira):
    """ひらがなを歌の一音（モーラ）のリストにする。"""
    out = []
    for ch in hira:
        if ch in SMALL and out:
            out[-1] += ch
        elif ch in NO_NOTE:
            if out:
                out[-1] += ch
        elif re.match(r"[\u3040-\u309f\u30a0-\u30ffa-zA-Z]", ch):
            out.append(ch)
    return out


def reading_items(line, kks):
    """行をかな読みの単位に分ける。[(元の文字列, ひらがな)]"""
    items = []
    rest = line
    # 補正辞書の語は先に切り出す
    pat = "(" + "|".join(re.escape(k) for k in READING_FIX) + ")"
    for part in re.split(pat, rest):
        if not part:
            continue
        if part in READING_FIX:
            items.append((part, READING_FIX[part]))
        else:
            for it in kks.convert(part):
                items.append((it["orig"], it["hira"]))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocals")
    ap.add_argument("lyrics")
    ap.add_argument("out")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--bpm", type=float, default=None, help="曲のBPM（16分の格子に寄せるため）")
    ap.add_argument("--first-beat", type=float, default=0.0, help="1拍目の時刻[秒]")
    args = ap.parse_args()

    import pykakasi
    import stable_whisper

    raw_lines = [l.strip() for l in open(args.lyrics, encoding="utf-8") if l.strip()]
    # 掛け声（かっこ書き）の印を残しつつ、記号を除く
    lines, is_call = [], []
    for l in raw_lines:
        is_call.append(l.startswith("(") or l.startswith("（"))
        l = re.sub(r"[()（）「」！？!?…。、]|\.\.\.", "", l)
        l = re.sub(r"[ 　]+", " ", l).strip()
        lines.append(l)

    # 1) 強制アライメント（Whisperは≠MEなどの記号を読めないので、読みに置き換えた文を渡す）
    def for_whisper(l):
        for k, v in READING_FIX.items():
            if not re.match(r"^[ぁ-ん]+$", v):
                continue
            if k in ("≠ME", "for ME"):
                l = l.replace(k, v)
        return l
    model = stable_whisper.load_model(args.model, device="cpu")
    res = model.align(args.vocals, "\n".join(for_whisper(l) for l in lines), language="ja",
                      original_split=True)
    segs = res.segments
    if len(segs) != len(lines):
        print(f"注意: 行数が一致しません（歌詞{len(lines)}行 / 合わせた結果{len(segs)}行）")

    # 2) 歌声の立ち上がり候補（音量の立ち上がり + 音程の変化）
    v = load_mono(args.vocals)
    env = librosa.onset.onset_strength(y=v, sr=SR, hop_length=HOP)
    env = env / (env.max() + 1e-9)
    on_amp = librosa.util.peak_pick(env, pre_max=4, post_max=4, pre_avg=12, post_avg=12, delta=0.01,
                                    wait=int(0.05 * SR / HOP))
    f0, voiced, _ = librosa.pyin(v, fmin=120, fmax=1100, sr=SR, hop_length=HOP * 2, frame_length=2048)
    midi = librosa.hz_to_midi(f0)
    on_pitch = []
    for i in range(3, len(midi) - 3):
        a, b = np.nanmedian(midi[i - 3:i]), np.nanmedian(midi[i:i + 3])
        if not np.isnan(a) and not np.isnan(b) and abs(b - a) >= 0.8:
            if not on_pitch or i - on_pitch[-1] > 4:
                on_pitch.append(i)
    t_amp = librosa.frames_to_time(on_amp, sr=SR, hop_length=HOP)
    w_amp = env[on_amp]
    t_pitch = librosa.frames_to_time(np.array(on_pitch, dtype=int), sr=SR, hop_length=HOP * 2)
    cand_t = np.concatenate([t_amp, t_pitch])
    cand_w = np.concatenate([w_amp, np.full(len(t_pitch), 0.3)])
    order = np.argsort(cand_t)
    cand_t, cand_w = cand_t[order], cand_w[order]
    rms = librosa.feature.rms(y=v, hop_length=HOP)[0]
    rms_db = 20 * np.log10(rms + 1e-9)

    kks = pykakasi.kakasi()
    out_lines = []
    prev_end = -1.0
    n_matched = n_total = 0
    grid_step = 60.0 / args.bpm / 4 if args.bpm else None
    grid_phase = args.first_beat
    for li, (line, seg) in enumerate(zip(lines, segs)):
        # 文字ごとの時刻（Whisperの語の区間を、その語の文字数で割る）
        chars, ctimes = [], []
        for w in seg.words:
            txt = w.word.strip()
            if not txt:
                continue
            n = len(txt)
            for k, ch in enumerate(txt):
                chars.append(ch)
                ctimes.append((w.start + (w.end - w.start) * k / n, w.start + (w.end - w.start) * (k + 1) / n))
        # 元の行（≠MEなどは読みに置換済み）の文字と対応付け
        wl = for_whisper(line).replace(" ", "")
        if len(chars) != len(wl):
            # 長さが合わない場合は行全体の区間で均等に割る
            ctimes = [(seg.start + (seg.end - seg.start) * k / len(wl),
                       seg.start + (seg.end - seg.start) * (k + 1) / len(wl)) for k in range(len(wl))]
        # 読みの単位ごとにモーラを並べ、区間内で均等に初期配置
        morae = []
        pos = 0
        for orig, hira in reading_items(line.replace(" ", ""), kks):
            span_len = len(for_whisper(orig))
            if span_len == 0:
                continue
            a = ctimes[min(pos, len(ctimes) - 1)][0]
            b = ctimes[min(pos + span_len - 1, len(ctimes) - 1)][1]
            pos += span_len
            ms = to_morae(hira)
            for k, m in enumerate(ms):
                morae.append({"kana": m, "t0": a + (b - a) * k / max(len(ms), 1),
                              "slot": (b - a) / max(len(ms), 1)})
        # 3) 実際の立ち上がりに合わせる（行ごとの最適化）
        #    候補 = 歌声の立ち上がり + 16分の格子点（立ち上がりがはっきりしない音のための弱い候補）
        #    Whisperが聞き取った音の間隔・立ち上がりの強さ・格子への近さを総合して、
        #    モーラの並びに最も自然な時刻の列を動的計画法で選ぶ
        if not morae:
            out_lines.append({"line": raw_lines[li], "call": is_call[li], "start": seg.start, "morae": []})
            continue
        lo = max(prev_end + 0.06, morae[0]["t0"] - 0.6)
        hi = morae[-1]["t0"] + 0.4
        m_c = (cand_t >= lo) & (cand_t <= hi)
        ct, cw = list(cand_t[m_c]), list(cand_w[m_c])
        if grid_step:
            # 弱い候補は8分の格子点だけ（立ち上がりのない所を16分に置かない）
            g8 = grid_step * 2
            g = grid_phase + np.ceil((lo - grid_phase) / g8) * g8
            while g <= hi:
                ct.append(g)
                cw.append(0.05)
                g += g8
        order = np.argsort(ct)
        ct, cw = np.array(ct)[order], np.array(cw)[order]
        def grid_pen(t):
            if not grid_step:
                return 0.0
            x = (t - grid_phase) / grid_step
            d = abs((x + 0.5) % 1 - 0.5)  # 16分の格子からのずれ（0〜0.5）
            on16 = int(round(x)) % 2 == 1  # 16分の位置（8分の格子に乗らない）
            return d * 1.2 + (0.25 if on16 else 0.0)
        nM, nC = len(morae), len(ct)
        INF = 1e9
        cost = np.full((nM, nC), INF)
        back = np.zeros((nM, nC), int)
        for j in range(nC):
            cost[0, j] = -cw[j] + grid_pen(ct[j]) + 0.8 * abs(ct[j] - morae[0]["t0"])
        for i in range(1, nM):
            exp_iv = morae[i]["t0"] - morae[i - 1]["t0"]
            for k in range(nC):
                best, bj = INF, 0
                for j in range(k):
                    iv = ct[k] - ct[j]
                    if iv < 0.06 or cost[i - 1, j] >= INF:
                        continue
                    c = cost[i - 1, j] + 2.0 * abs(iv - exp_iv) / max(exp_iv, 0.1) * 0.3
                    if c < best:
                        best, bj = c, j
                if best < INF:
                    cost[i, k] = best - cw[k] + grid_pen(ct[k])
                    back[i, k] = bj
        k = int(np.argmin(cost[nM - 1]))
        if cost[nM - 1, k] >= INF:
            for m in morae:
                m["t"], m["matched"] = m["t0"], False
        else:
            path = [k]
            for i in range(nM - 1, 0, -1):
                k = back[i, k]
                path.append(k)
            path.reverse()
            for m, j in zip(morae, path):
                m["t"] = float(ct[j])
                m["matched"] = bool(cw[j] > 0.05)
        for m in morae:
            n_total += 1
            n_matched += m["matched"]
        prev_end = morae[-1]["t"]
        out_lines.append({"line": raw_lines[li], "call": is_call[li],
                          "start": morae[0]["t"] if morae else seg.start,
                          "morae": [{"t": round(m["t"], 3), "kana": m["kana"], "matched": m["matched"]}
                                    for m in morae]})

    json.dump({"lines": out_lines}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(out_lines)}行 / {n_total}音（モーラ） / 実際の立ち上がりに合わせられた音 {n_matched}"
          f"（{n_matched / max(n_total, 1) * 100:.0f}%）")


if __name__ == "__main__":
    main()
