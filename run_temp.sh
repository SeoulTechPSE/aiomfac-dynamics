cd "$(dirname "$0")"
# 294.15 K counterparts of run_dw.sh (measured D_W(a_w), eta0 = VTF value at T): tables made with
#   T_K=294.15 python3 s1_phases.py && T_K=294.15 python3 s2_tables.py && T_K=294.15 python3 s3_gexfit.py
#   T_K=294.15 python3 water_diffusion.py
# sph1d.py --T scales the defaults: D_ref x T/290.15 (with --eta_ref fixed: D eta/T constant, Stokes-Einstein) and
# Dg x (T/290.15)^1.75. The *_D290 runs kept D 1e-10 and Dg 2.5e-5 (first version; t90/t99 within 0.7 %).
S=results/MBTCA
B="--system $S --T 294.15 --rh_ref 0.75 --rh0 0.85 --n 600 --grade 10 --dtmax 2 --nsnap 50 --wmin 1e-6 --lfloor 1e-7 --rh 0.30 --visc 1 --mob3 1 --eta_ref 0.008603994797084933"
run() { tag=$1; shift; [ -f runs/${tag}_meta.json ] || python3 sph1d.py $B "$@" --tag $tag > runs/$tag.log 2>&1; }
run soa294_rh0.30_xi1_e0_dw_mbtca --dw_model mbtca --tend_s 2000 &
run soa294_rh0.30_xi1_e0_dw_m5as  --dw_model m5as  --tend_s 2000 &
wait
