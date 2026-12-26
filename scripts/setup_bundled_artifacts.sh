#!/usr/bin/env bash
# Copy bundled ML artifacts into ml/runs/ for production commands.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUNDLED="$ROOT/data/training/bundled"
RUNS="$ROOT/ml/runs"
mkdir -p "$RUNS"
install() { cp -f "$BUNDLED/$1" "$RUNS/$2"; echo "Installed $2"; }
install v4_production/struct_fg_family_v4_ontology_latest.joblib struct_fg_family_v4_ontology_latest.joblib
install v4_production/struct_fg_specific_v4_ontology_latest.joblib struct_fg_specific_v4_ontology_latest.joblib
install v4_production/ds_v4_family_spectral_evidence_v2_nist.npz ds_v4_family_spectral_evidence_v2_nist.npz
install v4_production/ds_v4_family_spectral_evidence_v2_nist.meta.json ds_v4_family_spectral_evidence_v2_nist.meta.json
install v4_production/ds_v4_specific_spectral_evidence_v2_nist.npz ds_v4_specific_spectral_evidence_v2_nist.npz
install v4_production/ds_v4_specific_spectral_evidence_v2_nist.meta.json ds_v4_specific_spectral_evidence_v2_nist.meta.json
install v4_production/pubchem_train_writable.json pubchem_train_writable.json
install student_hybrid_cnn_4ch_stageb_clean_43h/student_hybrid_cnn_4ch_stageb_clean_43h.onnx student_hybrid_cnn_4ch_stageb_clean_43h.onnx
install student_hybrid_cnn_4ch_stageb_clean_43h/student_hybrid_cnn_4ch_stageb_clean_43h_meta.json student_hybrid_cnn_4ch_stageb_clean_43h_meta.json
install student_hybrid_cnn_4ch_stageb_clean_66h_wide/student_hybrid_cnn_4ch_stageb_clean_66h_wide.onnx student_hybrid_cnn_4ch_stageb_clean_66h_wide.onnx
install student_hybrid_cnn_4ch_stageb_clean_66h_wide/student_hybrid_cnn_4ch_stageb_clean_66h_wide_meta.json student_hybrid_cnn_4ch_stageb_clean_66h_wide_meta.json
install student_hybrid_cnn_4ch_stageb_clean_66h_wide/dag_edges_clean_66h.json dag_edges_clean_66h.json
echo "Done."
