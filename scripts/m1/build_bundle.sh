#!/usr/bin/env bash
# Builds dist/ttc_m1_setup.sh: one self-extracting script for the second Mac. Copy it over and run
#   bash ttc_m1_setup.sh
# It unpacks the code (src/, configs/strand_b/m1/, run.sh, collect.sh) to ~/ttc_m1 and starts run.sh in the
# background (nohup + caffeinate, so closing the terminal is fine; keep the lid open or on power). Running it
# again re-unpacks the code and resumes the queue; existing results in ~/ttc_m1/runs are kept.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p dist
tmp=$(mktemp -d)
mkdir -p "$tmp/configs/strand_b"
cp -R src "$tmp/"
cp -R configs/strand_b/m1 "$tmp/configs/strand_b/"
cp scripts/m1/run.sh scripts/m1/collect.sh "$tmp/"
find "$tmp" \( -name __pycache__ -o -name .DS_Store \) -prune -exec rm -rf {} +
out=dist/ttc_m1_setup.sh
cat > "$out" <<'EOF'
#!/usr/bin/env bash
# Self-extracting setup for the second Mac (built by scripts/m1/build_bundle.sh). Unpacks to ~/ttc_m1 and starts
# the queue in the background. Progress: tail -f ~/ttc_m1/runs/logs/m1_queue.log. Results: bash ~/ttc_m1/collect.sh
set -euo pipefail
DEST=${TTC_M1_DIR:-$HOME/ttc_m1}
if pgrep -f "ttc_m1.*run.sh|ttc_reasoning.strand_b.train.grid" > /dev/null; then
  echo "the queue is already running (pgrep -fl ttc_reasoning); not starting a second copy"; exit 1
fi
mkdir -p "$DEST/runs/logs"
rm -rf "$DEST/src" "$DEST/configs"
sed '1,/^__BUNDLE__$/d' "$0" | base64 -D | tar xz -C "$DEST"
cd "$DEST"
nohup caffeinate -i bash run.sh >> runs/logs/m1_queue.log 2>&1 &
sleep 2
echo "started in $DEST (pid $!). First run installs uv, Python 3.14 and torch (a few minutes)."
echo "  progress: tail -f $DEST/runs/logs/m1_queue.log    per worker: $DEST/runs/logs/m1_*_w0.log"
echo "  results:  bash $DEST/collect.sh  ->  ~/ttc_m1_results.tar.gz"
exit 0
__BUNDLE__
EOF
COPYFILE_DISABLE=1 tar cz -C "$tmp" . | base64 >> "$out"
chmod +x "$out"
rm -rf "$tmp"
echo "wrote $out ($(du -h "$out" | cut -f1))"
