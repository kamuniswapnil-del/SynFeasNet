"""
predict_hybrid.py  —  SynFeasNet v2
=====================================
Place this file in:  SynFeasNet/scripts/predict_hybrid.py

Usage:
    python inference/predict.py <input_csv> [output_csv]

    Or import:
        from inference.predict import predict
        result = predict("CCO")
        print(result)
"""

import os, sys
import csv
import hashlib
import torch
import torch.nn as nn
from torch_geometric.data import Batch

# ── Project root  (Dynamic evaluation) ────────────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.ann_branch       import ANNBranch, ANNFeatureExtractor
from models.gat_branch       import GATBranch, GraphBuilder
from models.chemBERTa_branch import ChemBERTaBranch, SMILESTokenizer, DEFAULT_MAX_LENGTH

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Checkpoint paths ─────────────────────────────────────────────────────────
HYBRID_CKPT   = os.path.join(PROJECT_ROOT, "checkpoints", "best_synfeasnet_hybrid.pth")
ORIGINAL_CKPT = os.path.join(PROJECT_ROOT, "checkpoints", "best_synfeasnet.pth")
CACHE_HYBRID  = os.path.join(PROJECT_ROOT, "data", "cache_hybrid")
CACHE_ORIG    = os.path.join(PROJECT_ROOT, "data", "cache")


# ══════════════════════════════════════════════════════════════════════════════
# MODEL  (must match train_hybrid.py exactly)
# ══════════════════════════════════════════════════════════════════════════════

class FusionHead(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(768, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class SynFeasNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ann_branch       = ANNBranch()
        self.gat_branch       = GATBranch()
        self.chemberta_branch = ChemBERTaBranch()
        self.fusion           = FusionHead()

    def forward(self, ann_x, graphs, input_ids, attention_mask):
        ann_emb  = self.ann_branch(ann_x)
        gat_emb  = self.gat_branch(graphs)
        chem_emb = self.chemberta_branch(input_ids, attention_mask)
        return self.fusion(torch.cat([ann_emb, gat_emb, chem_emb], dim=1))


# ══════════════════════════════════════════════════════════════════════════════
# SMILES VALIDATION + CHEMISTRY CONTEXT
# ══════════════════════════════════════════════════════════════════════════════

def _validate(smiles: str):
    """
    Returns (is_valid: bool, warning: str, chemistry_context: dict)
    chemistry_context is shown to the user alongside the prediction.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "RDKit could not parse this SMILES.", {}

    ring_info  = mol.GetRingInfo()
    ring_sizes = [len(r) for r in ring_info.AtomRings()]
    max_ring   = max(ring_sizes) if ring_sizes else 0

    # Enforce macrocycle-only inference: at least one ring and ring size >= 12.
    if not ring_sizes:
        return False, "Input is acyclic (no ring found). Provide a macrocyclic SMILES.", {}
    if max_ring < 12:
        return False, f"Largest ring size is {max_ring}; macrocycle requires ring size >= 12.", {}

    ctx = {
        "molecular_weight": round(Descriptors.MolWt(mol), 2),
        "num_heavy_atoms":  mol.GetNumHeavyAtoms(),
        "max_ring_size":    max_ring,
        "is_macrocycle":    max_ring >= 12,
        "num_rings":        len(ring_sizes),
    }

    warning = ""
    if mol.GetNumHeavyAtoms() > 150:
        warning = f"Large molecule ({mol.GetNumHeavyAtoms()} heavy atoms) — prediction may be less reliable."

    return True, warning, ctx


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

def _safe_load(path):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _load_model():
    """
    Loads the best available checkpoint.
    Returns (model, threshold, max_smiles_len, cache_hash, cache_dir)
    """
    if os.path.exists(HYBRID_CKPT):
        ckpt_path  = HYBRID_CKPT
        cache_dir  = CACHE_HYBRID
        label_ver  = "hybrid_v2"
        print(f"[predict] Using HYBRID model: {HYBRID_CKPT}")
    elif os.path.exists(ORIGINAL_CKPT):
        ckpt_path  = ORIGINAL_CKPT
        cache_dir  = CACHE_ORIG
        label_ver  = "original"
        print(f"[predict] Using ORIGINAL model (run train_hybrid.py for better results)")
    else:
        raise FileNotFoundError(
            "No checkpoint found. Run:\n"
            "  1. python scripts/build_hybrid_dataset.py\n"
            "  2. python scripts/train_hybrid.py"
        )

    ckpt = _safe_load(ckpt_path)

    model = SynFeasNet().to(device)

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
        threshold  = float(ckpt.get("threshold", 0.5))
        cfg        = ckpt.get("config", {})
        max_len    = int(cfg.get("max_smiles_len", DEFAULT_MAX_LENGTH))
        cache_hash = cfg.get("cache_hash", None)
        print(f"  Epoch     : {ckpt.get('epoch', '?')}")
        print(f"  Label ver : {cfg.get('label_version', label_ver)}")
        roc = ckpt.get("val_roc_auc"); pr = ckpt.get("val_pr_auc")
        if roc: print(f"  Val ROC   : {roc:.4f}")
        if pr:  print(f"  Val PR    : {pr:.4f}")
        print(f"  Threshold : {threshold:.4f}")
    else:
        # raw state dict with no metadata
        model.load_state_dict(ckpt)
        threshold  = 0.5
        max_len    = DEFAULT_MAX_LENGTH
        cache_hash = None

    model.eval()
    return model, threshold, max_len, cache_hash, cache_dir


def _load_extractors(max_len, cache_hash, cache_dir):
    """Loads the descriptor scaler that was saved during training."""
    if cache_hash is None:
        raise RuntimeError(
            "Checkpoint has no cache_hash.\n"
            "Retrain using train_hybrid.py to regenerate the scaler."
        )

    scaler_path = os.path.join(cache_dir, f"descriptor_scaler_{cache_hash}.npz")

    # fallback: check original cache dir too
    if not os.path.exists(scaler_path):
        alt = os.path.join(CACHE_ORIG, f"descriptor_scaler_{cache_hash}.npz")
        if os.path.exists(alt):
            scaler_path = alt
        else:
            raise FileNotFoundError(
                f"Descriptor scaler not found: {scaler_path}\n"
                f"Delete the cache folder and retrain."
            )

    ann_extractor = ANNFeatureExtractor()
    ann_extractor.load_descriptor_scaler(scaler_path)
    graph_builder = GraphBuilder()
    tokenizer     = SMILESTokenizer(max_length=max_len)
    return ann_extractor, graph_builder, tokenizer


def _confidence_label(prob: float, threshold: float) -> str:
    margin = abs(prob - threshold)
    if margin < 0.05:
        return "marginal (borderline)"
    if margin < 0.20:
        return "moderate"
    return "high"


# ══════════════════════════════════════════════════════════════════════════════
# LAZY GLOBALS  — loaded once on first call
# ══════════════════════════════════════════════════════════════════════════════

_MODEL         = None
_THRESHOLD     = None
_ANN_EXTRACTOR = None
_GRAPH_BUILDER = None
_TOKENIZER     = None
_SCSCORE_MODEL = None
_SYBA_MODEL    = None


def _ensure_loaded():
    global _MODEL, _THRESHOLD, _ANN_EXTRACTOR, _GRAPH_BUILDER, _TOKENIZER
    if _MODEL is None:
        _MODEL, _THRESHOLD, max_len, cache_hash, cache_dir = _load_model()
        _ANN_EXTRACTOR, _GRAPH_BUILDER, _TOKENIZER = \
            _load_extractors(max_len, cache_hash, cache_dir)


def _load_scscore_model():
    global _SCSCORE_MODEL
    if _SCSCORE_MODEL is None:
        from scscore.standalone_model_numpy import SCScorer
        model = SCScorer()
        weight_path = os.path.join(
            PROJECT_ROOT,
            "scscore",
            "models",
            "full_reaxys_model_1024bool",
            "model.ckpt-10654.as_numpy.json.gz",
        )
        if not os.path.exists(weight_path):
            weight_path = os.path.join(
                PROJECT_ROOT,
                "scscore",
                "models",
                "model.ckpt-10654.as_numpy.json.gz",
            )
        model.restore(weight_path, FP_len=1024)
        _SCSCORE_MODEL = model
    return _SCSCORE_MODEL


def _compute_basic_properties(smiles: str):
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None, None
        ring_info = mol.GetRingInfo()
        ring_sizes = [len(r) for r in ring_info.AtomRings()]
        ring_size_max = max(ring_sizes) if ring_sizes else 0
        mol_wt = float(Descriptors.MolWt(mol))
        num_atoms = int(mol.GetNumAtoms())
        return ring_size_max, mol_wt, num_atoms
    except Exception:
        return None, None, None


def _compute_scaffold_hash(smiles: str):
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold_smiles = Chem.MolToSmiles(scaffold, isomericSmiles=True)
        return hashlib.md5(scaffold_smiles.encode("utf-8")).hexdigest()
    except Exception:
        return None


def _compute_sascore(smiles: str):
    try:
        from rdkit import Chem
        from scscore.utils.SA_Score import sascorer
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return float(sascorer.calculateScore(mol))
    except Exception:
        return None


def _compute_scscore(smiles: str):
    try:
        model = _load_scscore_model()
        _, score = model.get_score_from_smi(smiles)
        return float(score)
    except Exception:
        return None


def _compute_syba(smiles: str):
    global _SYBA_MODEL
    try:
        from syba.syba import Syba
        if _SYBA_MODEL is None:
            _SYBA_MODEL = Syba()
        return float(_SYBA_MODEL.predict(smiles))
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def predict(smiles: str) -> dict:
    """
    Predict synthesizability for a single SMILES string.

    Returns:
        {
            "probability"  : float in [0, 1],
            "label"        : "Synthesizable" or "Not Synthesizable",
            "threshold"    : float,
            "confidence"   : "high" / "moderate" / "marginal (borderline)",
            "chemistry"    : dict  (MW, num_heavy_atoms, max_ring_size, ...),
            "warning"      : str   (empty string if no issues),
        }
    """
    _ensure_loaded()

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a non-empty string.")
    smiles = smiles.strip()

    valid, warning, chemistry = _validate(smiles)
    if not valid:
        raise ValueError(f"Invalid SMILES — {warning}")

    # ANN features
    ann_feat = torch.tensor(
        _ANN_EXTRACTOR.compute(smiles), dtype=torch.float32
    ).unsqueeze(0).to(device)

    # Graph features
    graph = Batch.from_data_list([_GRAPH_BUILDER.build(smiles)]).to(device)

    # SMILES tokens
    tok       = _TOKENIZER(smiles)
    input_ids = tok["input_ids"].to(device)
    attn_mask = tok["attention_mask"].to(device)

    with torch.no_grad():
        logits = _MODEL(ann_feat, graph, input_ids, attn_mask)
        prob   = torch.sigmoid(logits).item()

    return {
        "probability": round(prob, 4),
        "label":       "Synthesizable" if prob >= _THRESHOLD else "Not Synthesizable",
        "threshold":   round(_THRESHOLD, 4),
        "confidence":  _confidence_label(prob, _THRESHOLD),
        "chemistry":   chemistry,
        "warning":     warning,
    }


def predict_batch(smiles_list: list) -> list:
    """Predict synthesizability for a list of SMILES strings."""
    results = []
    for smi in smiles_list:
        try:
            out        = predict(smi)
            out["smiles"] = smi
            results.append(out)
        except Exception as e:
            results.append({"smiles": smi, "error": str(e)})
    return results


def predict_to_csv(smiles_list: list, output_path: str) -> str:
    headers = [
        "Smiles",
        "ScaffoldHash",
        "Ringsize",
        "Mol_wt",
        "Num_atoms",
        "confidence",
        "SFS-prob",
        "finalverdict",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()

        for smi in smiles_list:
            ring_size, mol_wt, num_atoms = _compute_basic_properties(smi)
            row = {
                "Smiles": smi,
                "ScaffoldHash": _compute_scaffold_hash(smi),
                "Ringsize": ring_size,
                "Mol_wt": mol_wt,
                "Num_atoms": num_atoms,
                "confidence": None,
                "SFS-prob": None,
                "finalverdict": None,
            }
            try:
                r = predict(smi)
                row["confidence"] = r["confidence"]
                row["SFS-prob"] = r["probability"]
                row["finalverdict"] = r["label"]
            except Exception as e:
                row["finalverdict"] = f"ERROR: {e}"

            writer.writerow(row)

    return output_path


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    input_csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJECT_ROOT, "inference.csv")
    output_csv = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PROJECT_ROOT, "prediction.csv")

    smiles_list = []
    with open(input_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "smiles" not in reader.fieldnames:
            raise ValueError("Input CSV must contain a 'smiles' column.")
        for row in reader:
            smi = (row.get("smiles") or "").strip()
            if smi:
                smiles_list.append(smi)

    if not smiles_list:
        raise ValueError("No SMILES found in input CSV.")

    predict_to_csv(smiles_list, output_csv)
    print(f"CSV saved to: {output_csv}")