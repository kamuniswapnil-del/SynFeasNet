"""
build_hybrid_dataset.py
========================
Upgrades dataset_full_clean.csv → dataset_hybrid.csv

WHAT THIS FIXES:
  - 8,959 real ChEMBL drugs were labeled 0 (mislabeled!)
  - label_synthesizable was a pure heuristic cutoff, not chemistry truth
  - Model was trained on 82K negatives vs 6.7K positives (12:1 imbalance)
    with many of those negatives being REAL synthesized molecules

NEW LABEL LOGIC (chemistry-first):
  trusted_positive = 1  →  label_final = 1,  confidence = high
  trusted_negative = 1  →  label_final = 0,  confidence = high
  heuristic agree synth →  label_final = 1,  confidence = medium
  heuristic agree hard  →  label_final = 0,  confidence = medium
  ambiguous             →  label_final = -1, confidence = low  (EXCLUDED from training)

RUN: python build_hybrid_dataset.py
OUTPUT: data/processed/dataset_hybrid.csv
"""

import os
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV    = os.path.join(PROJECT_ROOT, "data", "processed", "dataset_full_clean.csv")
OUTPUT_CSV   = os.path.join(PROJECT_ROOT, "data", "processed", "dataset_hybrid.csv")

# ── Thresholds (chemistry-based, not arbitrary) ────────────────────────────
# SAScore: 1=easy, 10=impossible. <=4 = clearly accessible, >=6.5 = very hard
SA_SYNTH_CUTOFF  = 4.5   # ≤ this → evidence of synthesizability
SA_HARD_CUTOFF   = 6.5   # ≥ this → evidence of difficulty

# SYBA: >0 = drug-like/synthesizable, <0 = not
SYBA_SYNTH_CUTOFF = 0.0  # > 0 = synthesizable signal

# SCScore: 1=easy, 5=hard. ≤3.5 = accessible
SCS_SYNTH_CUTOFF = 3.8   # ≤ this → synthesizable signal
SCS_HARD_CUTOFF  = 4.5   # ≥ this → hard signal

# ── Trusted positive sources ────────────────────────────────────────────────
# These are real synthesized compounds by definition
TRUSTED_POSITIVE_SOURCES = {"ChEMBL", "PubChem"}

# ── Chemistry sanity checks for negatives ──────────────────────────────────
def has_chemistry_problems(smiles: str) -> bool:
    """
    Returns True if molecule has clear chemical impossibilities.
    Only flag things we are CERTAIN about.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return True  # unparseable = definitely invalid

        # Valence problems (RDKit will have already flagged these via sanitization)
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return True

        # More than 4 consecutive triple bonds — chemically unstable
        # (simple heuristic for pathological generated structures)
        triple_count = sum(1 for b in mol.GetBonds()
                           if b.GetBondTypeAsDouble() == 3.0)
        if triple_count > 4:
            return True

        # Atoms with clearly wrong valence (e.g. pentavalent carbon)
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 6 and atom.GetExplicitValence() > 4:
                return True
            if atom.GetAtomicNum() == 7 and atom.GetExplicitValence() > 4:
                return True

        return False
    except Exception:
        return True


def classify_molecule(row) -> tuple[int, int, int, str]:
    """
    Returns (trusted_positive, trusted_negative, label_final, label_confidence)
    for one molecule row.

    Priority order:
      1. Chemistry problems → trusted_negative
      2. Trusted source (ChEMBL/PubChem) → trusted_positive
      3. Heuristic agreement → medium confidence label
      4. Otherwise → ambiguous (-1)
    """
    source   = str(row.get("source", "")).strip()
    sascore  = row.get("sascore",   np.nan)
    syba     = row.get("syba_score", np.nan)
    scscore  = row.get("scscore",   np.nan)
    smiles   = str(row.get("smiles_canonical", ""))

    trusted_positive = 0
    trusted_negative = 0

    # ── Step 1: Hard chemistry negatives ──────────────────────────────
    if has_chemistry_problems(smiles):
        trusted_negative = 1
        return trusted_positive, trusted_negative, 0, "high"

    # ── Step 2: Trusted positive sources ──────────────────────────────
    # ChEMBL and PubChem molecules are REAL synthesized compounds.
    # Regardless of what heuristic scores say, if it's in ChEMBL it exists.
    if source in TRUSTED_POSITIVE_SOURCES:
        trusted_positive = 1
        return trusted_positive, trusted_negative, 1, "high"

    # ── Step 3: Heuristic agreement (ZINC and generated mols) ─────────
    # Only use heuristics when we don't have chemistry ground truth.
    # Require MULTIPLE scores to agree to avoid noise.

    sa_ok   = (not np.isnan(sascore))  and (sascore <= SA_SYNTH_CUTOFF)
    syba_ok = (not np.isnan(syba))     and (syba > SYBA_SYNTH_CUTOFF)
    scs_ok  = (not np.isnan(scscore))  and (scscore <= SCS_SYNTH_CUTOFF)

    sa_hard   = (not np.isnan(sascore))  and (sascore >= SA_HARD_CUTOFF)
    syba_hard = (not np.isnan(syba))     and (syba < -10.0)   # strongly negative
    scs_hard  = (not np.isnan(scscore))  and (scscore >= SCS_HARD_CUTOFF)

    synth_votes = int(sa_ok) + int(syba_ok) + int(scs_ok)
    hard_votes  = int(sa_hard) + int(syba_hard) + int(scs_hard)

    # Need at least 2 of 3 scores to agree
    if synth_votes >= 2:
        return trusted_positive, trusted_negative, 1, "medium"

    if hard_votes >= 2:
        return trusted_positive, trusted_negative, 0, "medium"

    # ── Step 4: Ambiguous — exclude from binary training ──────────────
    return trusted_positive, trusted_negative, -1, "low"


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("Building dataset_hybrid.csv")
    print("=" * 65)

    print(f"\nLoading: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    print(f"Loaded {len(df)} molecules")

    print("\nOriginal label distribution:")
    print(df["label_synthesizable"].value_counts())
    print("\nOriginal source distribution:")
    print(df["source"].value_counts())

    # ── Apply chemistry-first labeling ────────────────────────────────
    print("\nApplying chemistry-first labeling...")
    print("(This may take 1-2 minutes for chemistry problem checks)")

    results = df.apply(classify_molecule, axis=1, result_type="expand")
    results.columns = ["trusted_positive", "trusted_negative", "label_final", "label_confidence"]

    df = pd.concat([df, results], axis=1)

    # ── Report ────────────────────────────────────────────────────────
    print("\n" + "─" * 55)
    print("NEW LABEL DISTRIBUTION (label_final):")
    print(df["label_final"].value_counts())

    print("\nCONFIDENCE DISTRIBUTION:")
    print(df["label_confidence"].value_counts())

    print("\nTRUSTED POSITIVE count:", df["trusted_positive"].sum())
    print("TRUSTED NEGATIVE count:", df["trusted_negative"].sum())

    # How many ChEMBL molecules are now correctly labeled positive?
    chembl_now_positive = df[(df["source"] == "ChEMBL") & (df["label_final"] == 1)]
    print(f"\nChEMBL molecules now labeled POSITIVE: {len(chembl_now_positive)}")
    print(f"  (were mislabeled 0 before: {len(df[(df['source']=='ChEMBL') & (df['label_synthesizable']==0)])})")

    # Molecules dropped (ambiguous)
    ambiguous = df[df["label_final"] == -1]
    print(f"\nAmbiguous molecules (excluded from training): {len(ambiguous)}")
    training_ready = df[df["label_final"].isin([0, 1])]
    print(f"Training-ready molecules: {len(training_ready)}")

    pos = (training_ready["label_final"] == 1).sum()
    neg = (training_ready["label_final"] == 0).sum()
    print(f"  Positive (synthesizable): {pos} ({100*pos/len(training_ready):.1f}%)")
    print(f"  Negative (not synth):     {neg} ({100*neg/len(training_ready):.1f}%)")
    print(f"  Class ratio: 1:{neg//max(pos,1):.0f}")

    # ── Save ──────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved → {OUTPUT_CSV}")
    print(f"Columns: {list(df.columns)}")
    print("\nDone. Run train_hybrid.py next.")