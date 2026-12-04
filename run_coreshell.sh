cd "$(dirname "$0")"
# Core-shell start (--init coreshell): the two-phase equilibrium at --rh0 (tie line of the G_ex fit, lever rule on the
# organic:AS ratio, AS-rich core, organic shell). Hold test (RH stays at rh0: the state must not move) and a step to RH
# 0.30 with measured D_W (3-MBTCA), as soa_rh0.30_xi1_e0_dw_mbtca but from RH 0.80 phase separated.
S=results/MBTCA
B="--system $S --rh_ref 0.75 --init coreshell --n 600 --grade 10 --dtmax 2 --nsnap 50 --wmin 1e-6 --lfloor 1e-7 --visc 1 --mob3 1 --eta_ref 0.008603994797084933 --dw_model mbtca"
run() { tag=$1; shift; [ -f runs/${tag}_meta.json ] || python3 sph1d.py $B "$@" --tag $tag > runs/$tag.log 2>&1; }
run cs_hold_rh0.80 --rh0 0.80 --rh 0.80 --tend_s 100 &
run soa_cs0.80_rh0.30_xi1_e0_dw_mbtca --rh0 0.80 --rh 0.30 --tend_s 2000 &
wait
