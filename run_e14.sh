#!/bin/bash
# E14 of the work plan: propagation of the viscosity error of V into the drying dynamics. E11 case a (step RH 0.92 -> 0.30,
# core-shell start, 10 um, 294.15 K, three-mobility fast mode, H = 0, --s_floor smooth), for f_d 0.3 / 0.5 (DI03 / DI05) and
# both D_W bounds (Lienhard 2015 SOA / Price 2015 SOM), with the viscosity set of the table (s2_tables.py, eta_idx):
#   1  Tg - 16 K   2  Tg + 16 K   (V's random-split out-of-fold error)
#   4  Tg - 21 K   3  Tg + 21 K   (V's cluster-split error)
#   5  Tg of V, mole-fraction organic mixing instead of G2020
# The reference (eta_idx 0) is E11's run (runs/e11/e11_<p>_<dw>_a): same arguments. Settings are copied from run_e11.sh.
# Runs go to runs/e14/, four at a time (JOBS); finished runs (meta file present) are skipped. Then: python3 e14_summary.py
cd "$(dirname "$0")"
export T_K=294.15
OUT=runs/e14; mkdir -p $OUT
JOBS=${JOBS:-4}
COMMON="--T 294.15 --rh_ref 0.75 --init coreshell --wet 0 --grade 10 --dtmax 2 --nsnap 240 --wmin 1e-6 --lfloor 1e-7 \
 --visc 1 --mob3 1 --eta_ref 0.008603994797084933 --s_floor smooth --out $OUT"
tend() { [ "$1" = soa_lienhard ] && echo 12000 || echo 3000; }
dtx() { [ "$1" = soa_lienhard ] && echo "--dtmax 8" || echo ""; }
short() { [ "$1" = soa_lienhard ] && echo lien || echo price; }
list() {
  for dw in soa_lienhard som_price15; do      # slow Lienhard runs first
    for k in 3 2 4 1 5; do
      for P in DI03 DI05; do
        p=$(echo $P | tr A-Z a-z)
        echo "e14_${p}_$(short $dw)_e$k|--system results/$P --dw_model $dw --n 600 --tend_s $(tend $dw) --rh0 0.92 --rh 0.30 --eta_idx $k $(dtx $dw)"
      done
    done
  done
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
