#!/usr/bin/env bash
# Local (MPS) queue, 28-30 Nov: one GPU job (or one 2-worker grid) at a time, each item starting as the previous ends.
#   0. wait for chain_bc5_bc6b.sh (B-C6b length extrapolation, then B-C5 interventions)
#   1. fixed-point probe of the looped models (b1_loop)               ~0.5 h
#   2. E7 probes of the remaining CoT models (k <= 128, then k <= 2048)  ~1-2 h
#   3. bc6_pilot (T3/T4/T6 learnability, 6 cells, 2 workers)          ~2-3 h
#   4. bc6a_strategy (42 cells, 2 workers; T3 only if the pilot's T4 cells stay at the floor)  ~25-35 h
#   5. E3 by doubling depth (b1_depth_form_local: A5 L16, L32 at cap 512)  filler, > 1 day
# Config names are not on this script's command line, so other scripts' pgrep wait loops cannot match it.
cd "$(dirname "$0")/../.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8  # see chain_bc5_bc6b.sh
PY=.venv/bin/python
S=runs/strand_b
grid2() {  # $1 config, $2 log tag: 2 workers on one grid
  for w in 0 1; do
    $PY -m ttc_reasoning.strand_b.train.grid "$1" > runs/logs/local_$2_w$w.log 2>&1 &
    sleep 10
  done
  wait
}
until [ "$(grep -c 'bc5 and bc6b done' runs/logs/local_chain_bc5_bc6b.log)" -ge 2 ]; do sleep 60; done
echo "$(date '+%d %T') 1 fixed-point probe"
$PY -m ttc_reasoning.strand_b.eval.fixed_point $S/b1_loop/*/ --out $S/fixed_point > runs/logs/local_fixed_point.log 2>&1
echo "$(date '+%d %T') 2 E7 probes"
P="-m ttc_reasoning.strand_b.eval.probe --k-min 1 --ratio 1.12 --n 512"
$PY $P --k-max 128 $(ls -d $S/b1_main/*_cot*_L6_*/ $S/m_shapes/*_cot_*/) --out $S/probe_e7 > runs/logs/local_probe_e7b.log 2>&1
$PY $P --k-max 2048 $(ls -d $S/b1_cot_scaling/*/ $S/b1_cot_scaling_nope/*/) --out $S/probe_e7_k2048 >> runs/logs/local_probe_e7b.log 2>&1
$PY $P --k-max 2048 $(ls -d $S/b1_cot_scaling_cont/*/) --out $S/probe_e7_k2048_cont >> runs/logs/local_probe_e7b.log 2>&1
echo "$(date '+%d %T') 3 bc6_pilot"
grid2 configs/strand_b/bc6_pilot.yaml bc6_pilot
T4=$($PY - <<'PY'
import glob, json
ks = [json.load(open(f))["k_star"] for f in glob.glob("runs/strand_b/bc6_pilot/T4_*/final.json")]
ks = [k["train"] if isinstance(k, dict) else k for k in ks]
print("ok" if ks and max(ks) > 2 else "floor")
PY
)
if [ "$T4" = ok ]; then BC6A=configs/strand_b/remote/bc6a_strategy.yaml; else BC6A=configs/strand_b/bc6a_strategy_t3.yaml; fi
echo "$(date '+%d %T') 4 bc6a (pilot T4: $T4) -> $BC6A"
grid2 $BC6A bc6a
echo "$(date '+%d %T') 5 E3 b1_depth_form_local"
grid2 configs/strand_b/b1_depth_form_local.yaml depth_form
echo "$(date '+%d %T') chain_30h done"
