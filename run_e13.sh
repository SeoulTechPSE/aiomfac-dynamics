#!/bin/bash
# E13 of the work plan: tau scaling with a water-based D_bar. Sizes 20 and 30 um (10 um = E11 case a / E15 cs80 runs)
# with the PHYSICAL interface width fixed: kappa_nd = kappa_10 (10 um/R0)^2, nodes n = 600 R0/10 um (same nodes per
# interface width). Cases: D-I f_d 0.3 / 0.5 (E11 case a: core-shell start at RH 0.92) and the MBTCA control (E15 cs80:
# core-shell start at RH 0.80), both D_W bounds, step to RH 0.30, settings of run_e11.sh / run_e15.sh. --dtmax is
# nondimensional (time unit R0^2/D_ref), so it scales with R0^2 by itself; tend_s is scaled here.
# Runs go to runs/e13/ (JOBS at a time); finished runs are skipped. Then: python3 e13_summary.py
cd "$(dirname "$0")"
export T_K=294.15
OUT=runs/e13; mkdir -p $OUT
JOBS=${JOBS:-4}
GRADE=${GRADE:-10}         # GRADE=100 bash run_e13.sh g100: the runs that collapse at grade 10 (dry-skin oscillation, E14)
COMMON="--T 294.15 --rh_ref 0.75 --init coreshell --wet 0 --grade $GRADE --dtmax 2 --nsnap 240 --wmin 1e-6 --lfloor 1e-7 \
 --visc 1 --mob3 1 --eta_ref 0.008603994797084933 --s_floor smooth --rh 0.30 --out $OUT"
list() {
  for dw in soa_lienhard som_price15; do          # slow Lienhard runs first
    for R in 30 20; do
      for c in di03 di05 mbtca; do
        [ $dw = soa_lienhard ] && { s=lien; te=12000; x="--dtmax 8"; } || { s=price; te=3000; x=""; }
        case $c in di03) sys="results/DI03 --rh0 0.92" ;; di05) sys="results/DI05 --rh0 0.92" ;;
                   mbtca) sys="results/MBTCA --rh0 0.80"; c=mbtcacs80 ;; esac
        f=$(python3 -c "print((10/$R)**2)")
        kP=$(python3 -c "print(f'{2e-4*$f:.6g}')"); kS=$(python3 -c "print(f'{2e-3*$f:.6g}')")
        echo "e13_${c}_${s}_R$R|--system $sys --dw_model $dw --R0_um $R --n $((60 * R)) --kP $kP --kS $kS --tend_s $((te * R * R / 100)) $x"
      done
    done
  done
}
run_one() {
  tag=${1%%|*}; args=${1#*|}; [ "$GRADE" = 10 ] || tag=${tag}_g$GRADE
  [ -f $OUT/${tag}_meta.json ] && exit 0
  python3 sph1d.py $COMMON $args --tag $tag > $OUT/$tag.log 2>&1
  echo "$(date +%H:%M) $tag $(tail -1 $OUT/$tag.log)"
}
[ "$1" = list ] && { list; exit 0; }
# grade 100 set: D-I f_d 0.5 with Price D_W at 20 / 30 um (10 um: runs/e14/e14_di05_price_e0_g100)
listg() { list | grep -E "^e13_di05_price_R(20|30)\|"; }
[ "$1" = g100 ] && { [ "$GRADE" = 100 ] || { echo "use GRADE=100"; exit 1; }; L=listg; } || L=list
export -f run_one; export COMMON OUT GRADE
$L | tr '\n' '\0' | xargs -0 -P $JOBS -I{} bash -c 'run_one "$@"' _ {}
