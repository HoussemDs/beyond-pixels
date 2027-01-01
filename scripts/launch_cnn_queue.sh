#!/usr/bin/env bash
# CNN v2 base seed jobs still missing. Usage: scripts/launch_cnn_queue.sh <job> <acct: pro|edu>
# job: full23 (near_bias full, seeds 2 3), r080_23 (near_bias r0.80 d0, seeds 2 3), n800c01 (no_bias r0.80 n800 control, seeds 0 1)
# Every job runs 2 seeds, one per GPU (BOTH-GPU rule). Launch only when the account has no other running GPU kernel. Settings = the verified 15/16 Nov launches
# (PROTOCOL v2, ARM base, EARLY_PATIENCE 4, MIN_EPOCHS 6, BATCH 8, ACCUM 4, 12 epochs, MAX_WALL_MIN 210).
set -euo pipefail
cd "$(dirname "$0")/.."
J=$1; ACC=$2; DRAWI=0; ARMSET=(); ARMTAG=""; WALL=210
case "$J" in
  full23)  SC=near_bias; SUB=full;   SEEDS='[2,3]'; TAG=_v2_full;     EXTRA=();;
  r080_23) SC=near_bias; SUB=r0.80;  SEEDS='[2,3]'; TAG=_v2_r080_d0;  EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.80_filenames.json');;
  n800c01) SC=no_bias;   SUB=n800;   SEEDS='[0,1]'; TAG=_v2_n800_d0;  EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.80_d0_filenames.json');;
  full45)  SC=near_bias; SUB=full;   SEEDS='[4,5]'; TAG=_v2_full;     EXTRA=();;
  full67)  SC=near_bias; SUB=full;   SEEDS='[6,7]'; TAG=_v2_full;     EXTRA=();;
  r080_45) SC=near_bias; SUB=r0.80;  SEEDS='[4,5]'; TAG=_v2_r080_d0;  EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.80_filenames.json');;
  far23)   SC=far_bias;  SUB=full;   SEEDS='[2,3]'; TAG=_v2_full;     EXTRA=();;
  nbfull23) SC=no_bias; SUB=full; SEEDS='[2,3]'; TAG=_v2_full; EXTRA=();;
  nbfull45) SC=no_bias; SUB=full; SEEDS='[4,5]'; TAG=_v2_full; EXTRA=();;
  far45)   SC=far_bias;  SUB=full;   SEEDS='[4,5]'; TAG=_v2_full;     EXTRA=();;
  r080_d1) SC=near_bias; SUB=r0.80;  SEEDS='[0,1]'; DRAWI=1; TAG=_v2_r080_d1;  EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.80_d1_filenames.json');;
  r080_d2) SC=near_bias; SUB=r0.80;  SEEDS='[0,1]'; DRAWI=2; TAG=_v2_r080_d2;  EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.80_d2_filenames.json');;
  r095_d1) SC=near_bias; SUB=r0.95;  SEEDS='[0,1]'; DRAWI=1; TAG=_v2_r095_d1;  EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_d1_filenames.json');;
  r095_d2) SC=near_bias; SUB=r0.95;  SEEDS='[0,1]'; DRAWI=2; TAG=_v2_r095_d2;  EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_d2_filenames.json');;
  stabbn01) SC=near_bias; SUB=r0.95;  SEEDS='[0,1]'; TAG=_v2stabbn_r095_d0; ARMTAG=-stabbn; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=stab --set DROPOUT=0.0 --set AUG=none --set EMA=0.98 --set LABEL_SMOOTH=0.1 --set BN_RECOMPUTE=256);;
  stabbn23) SC=near_bias; SUB=r0.95;  SEEDS='[2,3]'; TAG=_v2stabbn_r095_d0; ARMTAG=-stabbn; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=stab --set DROPOUT=0.0 --set AUG=none --set EMA=0.98 --set LABEL_SMOOTH=0.1 --set BN_RECOMPUTE=256);;
  augstab01) SC=near_bias; SUB=r0.95;  SEEDS='[0,1]'; TAG=_v2augstab_r095_d0; ARMTAG=-augstab; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=augstab --set DROPOUT=0.0 --set AUG=light --set EMA=0.98 --set LABEL_SMOOTH=0.1 --set BN_RECOMPUTE=256);;
  augstab23) SC=near_bias; SUB=r0.95;  SEEDS='[2,3]'; TAG=_v2augstab_r095_d0; ARMTAG=-augstab; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=augstab --set DROPOUT=0.0 --set AUG=light --set EMA=0.98 --set LABEL_SMOOTH=0.1 --set BN_RECOMPUTE=256);;
  augdrop01) SC=near_bias; SUB=r0.95;  SEEDS='[0,1]'; TAG=_v2augdrop_r095_d0; ARMTAG=-augdrop; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=augdrop --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0);;
  augdrop23) SC=near_bias; SUB=r0.95;  SEEDS='[2,3]'; TAG=_v2augdrop_r095_d0; ARMTAG=-augdrop; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=augdrop --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0);;
  dropstab01) SC=near_bias; SUB=r0.95;  SEEDS='[0,1]'; TAG=_v2dropstab_r095_d0; ARMTAG=-dropstab; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=dropstab --set DROPOUT=0.3 --set AUG=none --set EMA=0.98 --set LABEL_SMOOTH=0.1 --set BN_RECOMPUTE=256);;
  bal01)   SC=near_bias; SUB=r0.95;  SEEDS='[0,1]'; TAG=_v2balanced_r095_d0; ARMTAG=-balanced; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=balanced --set BALANCE=True);;
  bal23)   SC=near_bias; SUB=r0.95;  SEEDS='[2,3]'; TAG=_v2balanced_r095_d0; ARMTAG=-balanced; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=balanced --set BALANCE=True);;
  balnb01) SC=no_bias;   SUB=n740;   SEEDS='[0,1]'; TAG=_v2balanced_n740_d0; ARMTAG=-balanced; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json'); ARMSET=(--set ARM=balanced --set BALANCE=True);;
  bal080)  SC=near_bias; SUB=r0.80;  SEEDS='[0,1]'; TAG=_v2balanced_r080_d0; ARMTAG=-balanced; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.80_filenames.json'); ARMSET=(--set ARM=balanced --set BALANCE=True);;
  balfull01) SC=near_bias; SUB=full; SEEDS='[0,1]'; DRAWI=0; TAG=_v2balanced_full; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=();;
  balfar01) SC=far_bias; SUB=full; SEEDS='[0,1]'; DRAWI=0; TAG=_v2balanced_full; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=();;
  balnbfull01) SC=no_bias; SUB=full; SEEDS='[0,1]'; DRAWI=0; TAG=_v2balanced_full; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=();;
  balfull23) SC=near_bias; SUB=full; SEEDS='[2,3]'; DRAWI=0; TAG=_v2balanced_full; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=();;
  balfar23) SC=far_bias; SUB=full; SEEDS='[2,3]'; DRAWI=0; TAG=_v2balanced_full; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=();;
  bal095d1) SC=near_bias; SUB=r0.95; SEEDS='[0,1]'; DRAWI=1; TAG=_v2balanced_r095_d1; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_d1_filenames.json');;
  bal080d1) SC=near_bias; SUB=r0.80; SEEDS='[0,1]'; DRAWI=1; TAG=_v2balanced_r080_d1; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.80_d1_filenames.json');;
  bal095d2) SC=near_bias; SUB=r0.95; SEEDS='[0,1]'; DRAWI=2; TAG=_v2balanced_r095_d2; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_d2_filenames.json');;
  bal080d2) SC=near_bias; SUB=r0.80; SEEDS='[0,1]'; DRAWI=2; TAG=_v2balanced_r080_d2; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.80_d2_filenames.json');;
  bal080_23) SC=near_bias; SUB=r0.80; SEEDS='[2,3]'; DRAWI=0; TAG=_v2balanced_r080_d0; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.80_filenames.json');;
  balnb23) SC=no_bias; SUB=n740; SEEDS='[2,3]'; DRAWI=0; TAG=_v2balanced_n740_d0; ARMTAG=-balanced; ARMSET=(--set ARM=balanced --set BALANCE=True); EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json');;
  balaug01) SC=near_bias; SUB=r0.95; SEEDS='[0,1]'; TAG=_v2balaugdrop_r095_d0; ARMTAG=-balaugdrop; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=balaugdrop --set BALANCE=True --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0);;
  balaugnb01) SC=no_bias; SUB=n740; DRAWI=0; SEEDS='[0,1]'; TAG=_v2balaugdrop_n740_d0; ARMTAG=-balaugdrop; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json'); ARMSET=(--set ARM=balaugdrop --set BALANCE=True --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0);;
  balaugnb23) SC=no_bias; SUB=n740; DRAWI=0; SEEDS='[2,3]'; TAG=_v2balaugdrop_n740_d0; ARMTAG=-balaugdrop; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json'); ARMSET=(--set ARM=balaugdrop --set BALANCE=True --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0);;
  balaug23) SC=near_bias; SUB=r0.95; SEEDS='[2,3]'; TAG=_v2balaugdrop_r095_d0; ARMTAG=-balaugdrop; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=balaugdrop --set BALANCE=True --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0);;
  balfix01) SC=near_bias; SUB=r0.95; SEEDS='[0,1]'; TAG=_v2balaugfull_r095_d0; ARMTAG=-balaugfull; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=balaugfull --set BALANCE=True --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0 --set EARLY_PATIENCE=0);;
  balfix23) SC=near_bias; SUB=r0.95; SEEDS='[2,3]'; TAG=_v2balaugfull_r095_d0; ARMTAG=-balaugfull; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set ARM=balaugfull --set BALANCE=True --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0 --set EARLY_PATIENCE=0);;
  balfixnb01) SC=no_bias; SUB=n740; DRAWI=0; SEEDS='[0,1]'; TAG=_v2balaugfull_n740_d0; ARMTAG=-balaugfull; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json'); ARMSET=(--set ARM=balaugfull --set BALANCE=True --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0 --set EARLY_PATIENCE=0);;
  balfixnb23) SC=no_bias; SUB=n740; DRAWI=0; SEEDS='[2,3]'; TAG=_v2balaugfull_n740_d0; ARMTAG=-balaugfull; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json'); ARMSET=(--set ARM=balaugfull --set BALANCE=True --set DROPOUT=0.3 --set AUG=light --set EMA=0.0 --set LABEL_SMOOTH=0.0 --set BN_RECOMPUTE=0 --set EARLY_PATIENCE=0);;
  ep6r95) SC=near_bias; SUB=r0.95; SEEDS='[0,1]'; TAG=_v2ep6_r095_d0; ARMTAG=-ep6; WALL=100; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set EPOCHS=6 --set EARLY_PATIENCE=0 --set MIN_EPOCHS=6);;
  ep6nb) SC=no_bias; SUB=n740; DRAWI=0; SEEDS='[0,1]'; TAG=_v2ep6_n740_d0; ARMTAG=-ep6; WALL=100; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json'); ARMSET=(--set EPOCHS=6 --set EARLY_PATIENCE=0 --set MIN_EPOCHS=6);;
  ep24r95) SC=near_bias; SUB=r0.95; SEEDS='[0,1]'; TAG=_v2ep24_r095_d0; ARMTAG=-ep24; WALL=330; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set EPOCHS=24 --set EARLY_PATIENCE=0 --set MIN_EPOCHS=24);;
  ep24nb) SC=no_bias; SUB=n740; DRAWI=0; SEEDS='[0,1]'; TAG=_v2ep24_n740_d0; ARMTAG=-ep24; WALL=330; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json'); ARMSET=(--set EPOCHS=24 --set EARLY_PATIENCE=0 --set MIN_EPOCHS=24);;
  ep36r95) SC=near_bias; SUB=r0.95; SEEDS='[0,1]'; TAG=_v2ep36_r095_d0; ARMTAG=-ep36; WALL=480; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_subsets/near_bias_r0.95_filenames.json'); ARMSET=(--set EPOCHS=36 --set EARLY_PATIENCE=0 --set MIN_EPOCHS=36);;
  ep36nb) SC=no_bias; SUB=n740; DRAWI=0; SEEDS='[0,1]'; TAG=_v2ep36_n740_d0; ARMTAG=-ep36; WALL=480; EXTRA=(--set 'SUBSET_FILENAMES=@data/latents_nobias_subsets/no_bias_r0.95_d0_filenames.json'); ARMSET=(--set EPOCHS=36 --set EARLY_PATIENCE=0 --set MIN_EPOCHS=36);;
  *) echo "unknown job"; exit 1;;
esac
.venv/bin/python scripts/launch_kaggle.py ${DRY:+--dry-run} --account "$ACC" --slug "beyond-pixels-cnn2-${SC//_/-}-${SUB//./}-s${SEEDS//[^0-9]/}$([ "$DRAWI" != 0 ] && echo "-d$DRAWI")${ARMTAG}" --code-file kaggle/cnn_multiseed_kernel.py --gpu t4x2 \
  --datasets beyond-pixels-code-v2 --set "SCENARIO=$SC" --set "SEEDS=$SEEDS" --set "TAG=$TAG" --set "SUBSET=$SUB" --set DRAW=$DRAWI --set MAX_WALL_MIN=$WALL "${EXTRA[@]}" "${ARMSET[@]}" \
  --workdir "data/launch/$J"
