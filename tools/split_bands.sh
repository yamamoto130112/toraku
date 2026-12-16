#!/usr/bin/env bash
# 動画/音声ファイルから音声を抽出し、周波数帯域ごとに1分のMP4（スペクトログラム映像付き）を出力する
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

# 元の音声（全帯域）も1分で出力
ffmpeg -hide_banner -loglevel error -y -ss "$START" -t "$DUR" -i "$IN" -vn -c:a pcm_s16le -ar 44100 -ac 2 "$OUT/00_full.wav"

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
rm "$OUT/00_full.wav"
echo "done: $OUT/"
