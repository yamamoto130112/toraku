#!/usr/bin/env bash
# 動画/音声ファイルから音声を抽出・ノイズ除去し、周波数帯域ごとに1分のMP4（スペクトログラム映像付き）を出力する
# 使い方: tools/split_bands.sh 入力ファイル [開始秒=0] [長さ秒=60] [出力先=bands]
set -euo pipefail
IN="$1"; START="${2:-0}"; DUR="${3:-60}"; OUT="${4:-bands}"
mkdir -p "$OUT"

# 名前 低域Hz 高域Hz
BANDS=(
  "01_sub-bass       20    60"
  "02_bass           60   250"
  "03_low-mid       250   500"
  "04_mid           500  2000"
  "05_high-mid     2000  4000"
  "06_presence     4000  6000"
  "07_brilliance   6000 20000"
)

# 1) 音声を抽出し1分を切り出し
ffmpeg -hide_banner -loglevel error -y -ss "$START" -t "$DUR" -i "$IN" -vn -c:a pcm_s16le -ar 48000 -ac 2 "$OUT/raw.wav"

# 2) ノイズ除去（多段）
#   - highpass 20Hz   : 可聴域外の低域ゴロ・DC成分をカット
#   - adeclick/adeclip: プチノイズ・クリップ歪みを修復
#   - afftdn (tn=1)   : ノイズ床を自動追従するスペクトル減算（ヒス・定常ノイズ）＋2段目で残留除去
#   - anlmdn          : 非局所平均による広帯域ノイズのスムージング
#   - loudnorm        : 除去後の音量を -16 LUFS に正規化
# 強さは環境変数 DENOISE=strong(既定)/medium/light で切替
case "${DENOISE:-strong}" in
  strong) NR="afftdn=nr=40:nf=-35:tn=1:gs=8,afftdn=nr=20:nf=-50:tn=1" ;;
  medium) NR="afftdn=nr=30:nf=-40:tn=1,afftdn=nr=20:nf=-50:tn=1" ;;
  light)  NR="afftdn=nr=20:nf=-45:tn=1,afftdn=nr=8:nf=-55:tn=1" ;;
esac
DENOISE_CHAIN="highpass=f=20,adeclick,adeclip,${NR},anlmdn=s=0.0005:p=0.002:r=0.006,loudnorm=I=-16:TP=-1.5:LRA=11"
ffmpeg -hide_banner -loglevel error -y -i "$OUT/raw.wav" -af "$DENOISE_CHAIN" -ar 48000 -c:a pcm_s16le "$OUT/00_full.wav"
rm "$OUT/raw.wav"

for b in "${BANDS[@]}"; do
  read -r NAME LO HI <<<"$b"
  echo "-> $NAME (${LO}-${HI} Hz)"
  # 4次相当のバンドパス（ハイパス+ローパスを2段ずつ）、映像はスペクトログラム＋帯域ラベル
  ffmpeg -hide_banner -loglevel error -y -i "$OUT/00_full.wav" -filter_complex "
    [0:a]highpass=f=${LO}:poles=2,highpass=f=${LO}:poles=2,lowpass=f=${HI}:poles=2,lowpass=f=${HI}:poles=2,asplit[a][v];
    [v]showspectrum=s=1280x720:slide=scroll:mode=combined:color=intensity:scale=log:fscale=log:legend=0,format=yuv420p,
       drawtext=text='${NAME}  ${LO}-${HI} Hz':fontcolor=white:fontsize=40:x=30:y=30:box=1:boxcolor=black@0.5[vid]" \
    -map "[vid]" -map "[a]" -t "$DUR" -r 30 -c:v libx264 -preset veryfast -crf 23 -c:a aac -b:a 192k "$OUT/${NAME}.mp4"
done

# 比較用に全帯域の動画も作成
ffmpeg -hide_banner -loglevel error -y -i "$OUT/00_full.wav" -filter_complex "
  [0:a]asplit[a][v];[v]showspectrum=s=1280x720:slide=scroll:mode=combined:color=intensity:scale=log:fscale=log:legend=0,format=yuv420p,
  drawtext=text='00_full  (all bands)':fontcolor=white:fontsize=40:x=30:y=30:box=1:boxcolor=black@0.5[vid]" \
  -map "[vid]" -map "[a]" -t "$DUR" -r 30 -c:v libx264 -preset veryfast -crf 23 -c:a aac -b:a 192k "$OUT/00_full.mp4"
ffmpeg -hide_banner -loglevel error -y -i "$OUT/00_full.wav" -c:a pcm_s16le "$OUT/00_full_denoised.wav"
rm "$OUT/00_full.wav"
echo "done: $OUT/"
