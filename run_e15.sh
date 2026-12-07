#!/bin/bash
# E15 of the work plan: MBTCA control (follow-up 1 proxy) with E11's settings: 10 um, 294.15 K, three-mobility fast mode,
# measured D_W bounds (Lienhard 2015 SOA / Price 2015 SOM), H = 0, --s_floor smooth, step to RH 0.30.
# MBTCA separates only below RH 0.817 (294 K), so E11's core-shell start at 0.92 does not exist for it. Two starts:
#   a92   single phase at RH 0.92 (same start RH and wet radius as E11 case a; LLPS forms during drying)
#   cs80  equilibrium core-shell at RH 0.80 (same initial structure as E11)
# Diagnostic (mob-3): the same four runs with --eta_ref x 1e-3, i.e. organic and AS mobility 1000x lower (water mobility
# is the measured D_W, unchanged): MBTCA thermodynamics with a D-I-like organic mobility (log10 fac ~ -7 instead of -4).
# Compare with runs/e11/e11_di03_*_a and e11_di05_*_a (python3 e15_summary.py). Runs go to runs/e15/ (JOBS at a time);
# finished runs (meta file present) are skipped.
cd "$(dirname "$0")"
export T_K=294.15
OUT=runs/e15; mkdir -p $OUT
JOBS=${JOBS:-4}
GRADE=${GRADE:-10}
COMMON="--system results/MBTCA --T 294.15 --rh_ref 0.75 --wet 0 --grade $GRADE --dtmax 2 --nsnap 240 --wmin 1e-6 \
 --lfloor 1e-7 --visc 1 --mob3 1 --eta_ref 0.008603994797084933 --s_floor smooth --n 600 --rh 0.30 --out $OUT"
list() {
  for dw in soa_lienhard som_price15; do
    [ $dw = soa_lienhard ] && { s=lien; x="--tend_s 12000 --dtmax 8"; } || { s=price; x="--tend_s 3000"; }
    echo "e15_mbtca_${s}_a92|--init single --rh0 0.92 --dw_model $dw $x"
    echo "e15_mbtca_${s}_cs80|--init coreshell --rh0 0.80 --dw_model $dw $x"
    echo "e15_mbtca_${s}_a92_mob-3|--init single --rh0 0.92 --dw_model $dw $x --eta_ref 8.603994797084933e-06"
    echo "e15_mbtca_${s}_cs80_mob-3|--init coreshell --rh0 0.80 --dw_model $dw $x --eta_ref 8.603994797084933e-06"
  done
}
run_one() {
  tag=${1%%|*}; args=${1#*|}; [ "$GRADE" = 10 ] || tag=${tag}_g$GRADE
  [ -f $OUT/${tag}_meta.json ] && exit 0
  python3 sph1d.py $COMMON $args --tag $tag > $OUT/$tag.log 2>&1
  echo "$(date +%H:%M) $tag $(tail -1 $OUT/$tag.log)"
}
[ "$1" = list ] && { list; exit 0; }
export -f run_one; export COMMON OUT GRADE
list | tr '\n' '\0' | xargs -0 -P $JOBS -I{} bash -c 'run_one "$@"' _ {}
