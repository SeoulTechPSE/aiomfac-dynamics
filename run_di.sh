cd "$(dirname "$0")"
# D-I proxy (work plan sec. 1.3): pinonic + pinic acid (equal mass) + dimer C19H28O7, f_d 0.3 (DI03) and 0.5 (DI05),
# lumped into one fixed-ratio pseudo-component, AS 1:1, 294.15 K. Tables, G_ex fit, gate G3 check, sigma_num, and
# core-shell (RH 0.95) hold and smoke runs. H = 0 (--wet 0): with sigma_num ~15x MBTCA the wetting term makes the step
# collapse, and the organic shell covers the surface from the start (gate G1 of the plan considers H = 0 anyway).
export T_K=294.15
for P in DI03 DI05; do
  [ -f results/$P/tables_294K.npz ] || { SOA=$P python3 s1_phases.py && SOA=$P python3 s2_tables.py; }
  # fit region reaches the organic-rich phase (w_AS 5e-4-0.012, w_org to 0.98, w_water to 0.015); degree 14
  [ -f results/$P/gex_fit_294K.npz ] || GEX_SMIN=4e-4 GEX_PMAX=0.985 SOA=$P python3 s3_gexfit.py 14 0.015
  SOA=$P python3 g3_check.py > results/$P/g3_294K.txt
  [ -f runs/planar_${P}_294_meta.json ] || python3 sph1d.py --system results/$P --T 294.15 --rh_ref 0.75 --dim 1 --n 400 \
      --kP 2e-4 --kS 2e-3 --tend_s 0.02 --dtmax 2e-4 --nsnap 60 --implicit 0 --wmin 1e-6 --lfloor 1e-7 --quiet --tag planar_${P}_294 > runs/planar_${P}_294.log 2>&1
done
B="--system results/DI03 --T 294.15 --rh_ref 0.75 --init coreshell --wet 0 --n 600 --grade 10 --dtmax 2 --nsnap 6 --wmin 1e-6 --lfloor 1e-7 --visc 1 --mob3 1 --eta_ref 0.008603994797084933 --dw_model soa_lienhard --rh0 0.95"
[ -f runs/di03_hold095_meta.json ] || python3 sph1d.py $B --rh 0.95 --tend_s 20 --tag di03_hold095 > runs/di03_hold095.log 2>&1
[ -f runs/di03_smoke_meta.json ] || python3 sph1d.py $B --rh 0.30 --tend_s 30 --tag di03_smoke > runs/di03_smoke.log 2>&1
# E11 start RH decided as 0.92 (HANDOFF Session 3e): highest RH where gate G3 passes for both f_d with margin.
# The 0.95 runs above are kept as the start-RH sensitivity case (DI03 only; DI05 fails G3 at 0.95, ratio change 10.4 %).
for P in DI03 DI05; do
  p=$(echo $P | tr A-Z a-z); B92="${B/DI03/$P}"; B92="${B92/--rh0 0.95/--rh0 0.92}"
  [ -f runs/${p}_hold092_meta.json ] || python3 sph1d.py $B92 --rh 0.92 --tend_s 20 --tag ${p}_hold092 > runs/${p}_hold092.log 2>&1
  [ -f runs/${p}_smoke092_meta.json ] || python3 sph1d.py $B92 --rh 0.30 --tend_s 30 --tag ${p}_smoke092 > runs/${p}_smoke092.log 2>&1
done
