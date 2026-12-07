#! /bin/bash

uvr do_residue_forces.py --all-systems -T 293
uvr do_tica.py --all-systems -a pca_then_tica -r -c -b 100 -l 1000 -p 50 --validate
uvr calc_features.py --all-systems \
    -T 293 --dt-ps 0.06 \
    --directional \
    --slow-modes "pcatica-50-100-1000-res-coor_*/{system}.components.npz"
uvr normalize_features.py normalized-features.tsv residue-features-s10-dir-slow5_*/*.features.tsv
