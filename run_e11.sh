#!/bin/bash
# E11 of the work plan: drying of the D-I proxy + AS (1:1) particle, 10 um, 294.15 K, three-mobility fast mode,
# core-shell start at the equilibrium of RH 0.92 (HANDOFF Session 3e), H = 0, Tg of V (ML), G2020 organic mixing.
# Cases (each for f_d 0.3 / 0.5 = DI03 / DI05 and D_W lower / upper = Lienhard 2015 SOA / Price 2015 SOM, the ESI Vignes fit
# (som_price15; the follow-up-1 "x100" bracket som_price overestimated it 20-50 times at a_w 0.6-0.8)):
#   a  step 0.92 -> 0.30      b  step 0.92 -> 0.50      c6, c60, c600  ramp 0.92 -> 0.30 over 6, 60, 600 s
# plus the start-RH sensitivity (DI03, 0.95 -> 0.30, both D_W) and the grid check (DI03, Lienhard, case a, n 1200).
# --s_floor smooth: the hard w_AS floor in G_ex stalls Newton once the dry surface reaches w_AS < 1e-4 (HANDOFF 3f).
# Runs go to runs/e11/, four at a time (JOBS); finished runs (meta file present) are skipped. Then: python3 e11_summary.py
cd "$(dirname "$0")"
export T_K=294.15
OUT=runs/e11; mkdir -p $OUT
JOBS=${JOBS:-4}
COMMON="--T 294.15 --rh_ref 0.75 --init coreshell --wet 0 --grade 10 --dtmax 2 --nsnap 240 --wmin 1e-6 --lfloor 1e-7 \
 --visc 1 --mob3 1 --eta_ref 0.008603994797084933 --s_floor smooth --out $OUT --quiet"
# Lienhard (slow) step/ramp runs need ~12000 s to reach the final state (decay time ~2100 s); they use dtmax 8 there
# (checked against dtmax 2 up to 5000 s: runs/e11/tend5000). Case b (to RH 0.50) is done by 5000 s.
tend() { [ "$1" = soa_lienhard ] && { [ "$2" = b ] && echo 5000 || echo 12000; } || echo 3000; }
dtx() { [ "$1" = soa_lienhard ] && [ "$2" != b ] && echo "--dtmax 8" || echo ""; }
short() { [ "$1" = soa_lienhard ] && echo lien || echo price; }
list() {
  for case in a b c6 c60 c600; do
    for P in DI03 DI05; do
      for dw in soa_lienhard som_price15; do
        p=$(echo $P | tr A-Z a-z); te=$(tend $dw $case); n=600
        case $case in
          a) args="--rh0 0.92 --rh 0.30" ;;
          b) args="--rh0 0.92 --rh 0.50" ;;
          c*) r=${case#c}; args="--rh0 0.92 --rh 0.30 --ramp_s $r"; te=$((te + r)) ;;
        esac
        echo "e11_${p}_$(short $dw)_$case|--system results/$P --dw_model $dw --n $n --tend_s $te $args $(dtx $dw $case)"
      done
    done
  done
  for dw in soa_lienhard som_price15; do
    echo "e11_di03_$(short $dw)_a095|--system results/DI03 --dw_model $dw --n 600 --tend_s $(tend $dw a) --rh0 0.95 --rh 0.30 $(dtx $dw a)"
  done
  echo "e11_di03_lien_a_n1200|--system results/DI03 --dw_model soa_lienhard --n 1200 --tend_s 12000 --rh0 0.92 --rh 0.30 --dtmax 8"
}
run_one() {
  tag=${1%%|*}; args=${1#*|}
  [ -f $OUT/${tag}_meta.json ] && exit 0
  python3 sph1d.py $COMMON $args --tag $tag > $OUT/$tag.log 2>&1
  echo "$(date +%H:%M) $tag $(tail -1 $OUT/$tag.log)"
}
[ "$1" = list ] && { list; exit 0; }
export -f run_one; export COMMON OUT
list | tr '\n' '\0' | xargs -0 -P $JOBS -I{} bash -c 'run_one "$@"' _ {}
