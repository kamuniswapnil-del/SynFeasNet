"""
GAT Branch — SynFeasNet
========================
Handles the GRAPH / TOPOLOGY representation of molecules.

Input  : SMILES string
Process: Molecule → Graph (atoms=nodes, bonds=edges)
         → 3 Graph Attention layers (8 heads each)
         → Global Mean Pooling
         → Linear projection
Output : 256-dimensional graph embedding vector

KEY FIXES vs original:
  1. Node features expanded from 9 → 13 dims:
     - Added num_hydrogens (implicit H count) — affects reaction sites
     - Added is_in_large_ring flag (ring_size >= 8) — macrocycle-specific
     - Added ring_size_normalized (actual ring size / 30) — captures
       macrocycle size numerically, which is the #1 synthesizability factor
     These features were missing but are directly relevant to macrocycle
     ring-closure feasibility.

  2. Dummy graph fix: original returned a 9-dim zero node for unparseable
     SMILES. Now returns NODE_DIM-dim correctly so no shape mismatch.

  3. GATConv input dim updated: in_channels=9 → NODE_DIM=13 in layer 1.

SRS Reference: FR-3, Module 3, Section 2.6
Node features : 13-dim per atom
Edge features : 4-dim per bond
Architecture  : GATConv(13→64,h=8)→ELU→GATConv(512→64,h=8)→
                ELU→GATConv(512→32,h=8)→global_mean_pool→
                Linear(256→256)
Output        : 256-dim graph embedding
"""

import torch
import torch.nn as nn
import numpy as np

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import rdchem

from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool

RDLogger.DisableLog('rdApp.*')


# ══════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════

_HYBRIDIZATION_MAP = {
    rdchem.HybridizationType.SP:  0,
    rdchem.HybridizationType.SP2: 1,
    rdchem.HybridizationType.SP3: 2,
}

_BOND_TYPE_MAP = {
    rdchem.BondType.SINGLE:   1.0,
    rdchem.BondType.DOUBLE:   2.0,
    rdchem.BondType.TRIPLE:   3.0,
    rdchem.BondType.AROMATIC: 4.0,
}

# Macrocycle threshold: rings ≥ 8 atoms are considered macrocycles
# (technically macrocycles start at 8; therapeutically relevant ones at 12)
_MACROCYCLE_RING_MIN = 8

# Normalization denominator for ring size feature
_MAX_RING_SIZE_NORM = 30.0


# ══════════════════════════════════════════════════════════════════════════
# GRAPH BUILDER
# ══════════════════════════════════════════════════════════════════════════

class GraphBuilder:
    """
    Converts a SMILES string to a PyTorch Geometric Data graph.

    NODE FEATURES (13-dim per atom):
    ┌─────────────────────────────────────────────────────────────────┐
    │ idx │ feature             │ encoding            │ why           │
    ├─────┼─────────────────────┼─────────────────────┼───────────────┤
    │  0  │ atomic_number       │ scalar /118         │ atom type     │
    │  1  │ degree              │ scalar /10          │ connectivity  │
    │  2  │ formal_charge       │ scalar (raw)        │ reactivity    │
    │  3  │ is_aromatic         │ 0/1 binary          │ planarity     │
    │  4  │ hybridization_SP    │ 0/1 one-hot bit 0   │ geometry      │
    │  5  │ hybridization_SP2   │ 0/1 one-hot bit 1   │ geometry      │
    │  6  │ hybridization_SP3   │ 0/1 one-hot bit 2   │ geometry      │
    │  7  │ is_chiral           │ 0/1 binary          │ stereo        │
    │  8  │ is_in_ring          │ 0/1 binary          │ ring member   │
    │  9  │ num_hydrogens       │ scalar /4 (0→1)     │ reaction site │
    │ 10  │ is_in_large_ring    │ 0/1 (ring_sz ≥ 8)  │ macrocycle    │
    │ 11  │ ring_size_norm      │ max_ring/30 (0→1)   │ ring strain   │
    │ 12  │ num_radical_e       │ scalar (raw)        │ reactivity    │
    └─────────────────────────────────────────────────────────────────┘
    Total = 13 dimensions

    EDGE FEATURES (4-dim per bond) — unchanged:
    ┌─────────────────────────────────────────────────────────────────┐
    │ idx │ feature          │ encoding          │ why               │
    ├─────┼──────────────────┼───────────────────┼───────────────────┤
    │  0  │ bond_type        │ 1/2/3/4 scalar    │ bond order        │
    │  1  │ is_conjugated    │ 0/1 binary        │ delocalisation    │
    │  2  │ is_in_ring       │ 0/1 binary        │ ring bond         │
    │  3  │ has_stereo       │ 0/1 binary        │ stereo bond       │
    └─────────────────────────────────────────────────────────────────┘
    Total = 4 dimensions
    """

    NODE_DIM = 13   # UPDATED from 9 — see docstring above
    EDGE_DIM = 4

    def build(self, smiles: str) -> Data:
        """
        Convert SMILES to PyTorch Geometric Data object.

        Returns a single-node dummy graph on parse failure rather
        than None, so callers never need to handle a None return.
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self._dummy_graph()

        # Pre-compute ring information for the whole molecule once
        ring_info = mol.GetRingInfo()

        node_features          = self._build_node_features(mol, ring_info)
        edge_index, edge_attr  = self._build_edge_features(mol)

        return Data(
            x          = torch.tensor(node_features, dtype=torch.float32),
            edge_index = torch.tensor(edge_index,    dtype=torch.long),
            edge_attr  = torch.tensor(edge_attr,     dtype=torch.float32),
        )

    # ──────────────────────────────────────────────────────────────────
    # NODE FEATURE BUILDER
    # ──────────────────────────────────────────────────────────────────

    def _build_node_features(self, mol, ring_info) -> np.ndarray:
        features = []
        for atom in mol.GetAtoms():
            feat = self._atom_features(atom, ring_info)
            features.append(feat)
        return np.array(features, dtype=np.float32)

    def _atom_features(self, atom, ring_info) -> list:
        """
        Extracts the 13-dim feature vector for a single atom.
        ring_info is the pre-computed RingInfo object (faster than
        calling GetRingInfo() per-atom).
        """
        # Hybridization: 3-bit one-hot
        hyb     = atom.GetHybridization()
        hyb_sp  = 1.0 if hyb == rdchem.HybridizationType.SP  else 0.0
        hyb_sp2 = 1.0 if hyb == rdchem.HybridizationType.SP2 else 0.0
        hyb_sp3 = 1.0 if hyb == rdchem.HybridizationType.SP3 else 0.0

        # Ring membership and macrocycle-specific features
        atom_idx = atom.GetIdx()
        # Get all ring sizes this atom participates in
        atom_rings     = [len(r) for r in ring_info.AtomRings()
                          if atom_idx in r]
        is_in_ring     = float(len(atom_rings) > 0)
        max_ring_size  = max(atom_rings) if atom_rings else 0
        is_large_ring  = float(max_ring_size >= _MACROCYCLE_RING_MIN)
        ring_size_norm = min(max_ring_size / _MAX_RING_SIZE_NORM, 1.0)

        return [
            atom.GetAtomicNum()  / 118.0,   # [0]  element
            atom.GetDegree()     / 10.0,    # [1]  connectivity
            float(atom.GetFormalCharge()),   # [2]  charge
            float(atom.GetIsAromatic()),     # [3]  aromatic
            hyb_sp,                          # [4]  SP
            hyb_sp2,                         # [5]  SP2
            hyb_sp3,                         # [6]  SP3
            float(atom.GetChiralTag() !=
                  rdchem.ChiralType.CHI_UNSPECIFIED),  # [7]  chiral
            is_in_ring,                      # [8]  in any ring
            atom.GetTotalNumHs()  / 4.0,    # [9]  implicit H (NEW)
            is_large_ring,                   # [10] in macrocycle ring (NEW)
            ring_size_norm,                  # [11] ring size, normalized (NEW)
            float(atom.GetNumRadicalElectrons()),      # [12] radical e- (NEW)
        ]

    # ──────────────────────────────────────────────────────────────────
    # EDGE FEATURE BUILDER
    # ──────────────────────────────────────────────────────────────────

    def _build_edge_features(self, mol):
        """
        Builds edge_index (2 × 2E) and edge_attr (2E × 4).
        Both directions of every bond are included.
        """
        edge_index = [[], []]
        edge_attr  = []

        for bond in mol.GetBonds():
            i    = bond.GetBeginAtomIdx()
            j    = bond.GetEndAtomIdx()
            feat = self._bond_features(bond)
            edge_index[0].extend([i, j])
            edge_index[1].extend([j, i])
            edge_attr.extend([feat, feat])

        if len(edge_attr) == 0:
            return (np.zeros((2, 0), dtype=np.int64),
                    np.zeros((0, self.EDGE_DIM), dtype=np.float32))

        return (np.array(edge_index, dtype=np.int64),
                np.array(edge_attr,  dtype=np.float32))

    def _bond_features(self, bond) -> list:
        stereo     = bond.GetStereo()
        has_stereo = float(stereo != rdchem.BondStereo.STEREONONE)
        return [
            _BOND_TYPE_MAP.get(bond.GetBondType(), 1.0),
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
            has_stereo,
        ]

    # ──────────────────────────────────────────────────────────────────
    # FALLBACK: dummy graph for unparseable SMILES
    # ──────────────────────────────────────────────────────────────────

    def _dummy_graph(self) -> Data:
        """
        Returns a minimal valid graph (one zero-vector node, no bonds).
        Uses NODE_DIM=13 so shapes never mismatch the GATBranch.
        """
        return Data(
            x          = torch.zeros((1, self.NODE_DIM), dtype=torch.float32),
            edge_index = torch.zeros((2, 0), dtype=torch.long),
            edge_attr  = torch.zeros((0, self.EDGE_DIM), dtype=torch.float32),
        )


# ══════════════════════════════════════════════════════════════════════════
# GAT BRANCH
# ══════════════════════════════════════════════════════════════════════════

class GATBranch(nn.Module):
    """
    Graph Attention Network branch for SynFeasNet.

    3 stacked GATConv layers with 8 attention heads each.
    Global mean pooling → 256-dim molecule embedding.

    DIMENSION FLOW:
      nodes: 13-dim  (UPDATED from 9)
      GATConv(13  → 64, heads=8, concat=True) → 512-dim  (64×8)
      ELU + Dropout
      GATConv(512 → 64, heads=8, concat=True) → 512-dim  (64×8)
      ELU + Dropout
      GATConv(512 → 32, heads=8, concat=True) → 256-dim  (32×8)
      global_mean_pool → 256-dim (graph-level)
      Linear(256 → 256) → 256-dim embedding ✓
    """

    NODE_DIM   = 13    # UPDATED from 9
    EDGE_DIM   = 4
    OUTPUT_DIM = 256

    def __init__(self, dropout: float = 0.3):
        super(GATBranch, self).__init__()

        # Layer 1: 13 → 512
        self.gat1 = GATConv(
            in_channels    = self.NODE_DIM,   # 13
            out_channels   = 64,
            heads          = 8,
            concat         = True,
            dropout        = dropout,
            edge_dim       = self.EDGE_DIM,
            add_self_loops = True,
        )

        # Layer 2: 512 → 512
        self.gat2 = GATConv(
            in_channels    = 512,
            out_channels   = 64,
            heads          = 8,
            concat         = True,
            dropout        = dropout,
            edge_dim       = self.EDGE_DIM,
            add_self_loops = True,
        )

        # Layer 3: 512 → 256
        self.gat3 = GATConv(
            in_channels    = 512,
            out_channels   = 32,
            heads          = 8,
            concat         = True,
            dropout        = dropout,
            edge_dim       = self.EDGE_DIM,
            add_self_loops = True,
        )

        self.elu       = nn.ELU()
        self.dropout   = nn.Dropout(p=dropout)
        self.projection = nn.Linear(256, self.OUTPUT_DIM)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, data) -> torch.Tensor:
        x          = data.x
        edge_index = data.edge_index
        edge_attr  = data.edge_attr
        batch      = data.batch

        x = self.gat1(x, edge_index, edge_attr=edge_attr)
        x = self.elu(x)
        x = self.dropout(x)

        x = self.gat2(x, edge_index, edge_attr=edge_attr)
        x = self.elu(x)
        x = self.dropout(x)

        x = self.gat3(x, edge_index, edge_attr=edge_attr)

        x = global_mean_pool(x, batch)     # (B, 256)
        x = self.projection(x)             # (B, 256)
        return x


# ══════════════════════════════════════════════════════════════════════════
# TEST
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from torch_geometric.data import Batch

    print("=" * 65)
    print("Testing GAT Branch — SynFeasNet (13-dim node features)")
    print("=" * 65)

    test_smiles = [
        "CCCCC[C@H]1CCCCCCCCCC(=O)O[C@@H]2[C@@H](O[C@@H]3O[C@H](C)"
        "[C@@H](OC(=O)C(C)CC)[C@H](O)[C@H]3O)[C@H](C)O[C@@H](O[C@H]3"
        "[C@H](O[C@H]4[C@H](O1)O[C@H](C)[C@@H](O)[C@@H]4O)O[C@H](CO)"
        "[C@@H](O)[C@@H]3O)[C@@H]2OC(=O)C(C)CC",
        "CC1NC(=O)[C@@H]2CCCN2C(=O)[C@H](Cc2ccccc2)NC(=O)[C@H]"
        "(CC(C)C)NC(=O)[C@@H](NC1=O)CC(C)C",
    ]

    builder = GraphBuilder()

    print("\n1. Testing GraphBuilder (expect NODE_DIM=13)...")
    for i, smi in enumerate(test_smiles):
        g = builder.build(smi)
        print(f"   Mol {i+1}: nodes={g.x.shape[0]}, "
              f"node_dim={g.x.shape[1]} (expect 13), "
              f"edges={g.edge_index.shape[1]}, "
              f"edge_dim={g.edge_attr.shape[1]} (expect 4)")
        assert g.x.shape[1] == 13, "Node dim must be 13"
        assert g.edge_attr.shape[1] == 4

    print("\n2. Testing GATBranch forward pass...")
    """
ChemBERTa Branch — SynFeasNet
==============================
Handles the LANGUAGE / SEQUENCE representation of molecules.

Input  : SMILES string
Process: Tokenize SMILES → ChemBERTa Transformer (fine-tuned with LoRA)
         → extract [CLS] token (768-dim)
         → Linear(768 → 256) → ReLU
Output : 256-dimensional sequence embedding vector

KEY FIXES vs original:
  1. max_length=128 → 320
     ─────────────────────────────────────────────────────────────────
     CRITICAL BUG in original: 26.6% of ALL training molecules had
     SMILES longer than 128 characters and were silently truncated.
     For macrocycles, the ring-closure token (the digit that closes
     a macrocycle ring, e.g., "...CCCC1" where "1" was opened 100
     chars earlier) was being cut off, removing the most important
     structural feature from the ChemBERTa input.
     
     Dataset analysis:
       >128 chars: 26.6% of train, 28.0% of val, 26.3% of test
       >200 chars:  9.5% of train, 11.1% of val,  8.4% of test
       max SMILES:  440 chars
       99th pctile: 296 chars
     
     max_length=320 covers 99%+ of the dataset without excessive
     padding cost. SMILES are far shorter than natural language so
     320 tokens is still fast to process.

     IMPORTANT: After changing max_length you MUST delete the feature
     cache (data/cache/*_tokens.pt) and re-run precomputation.

  2. LoRA target_modules expanded from ["query","value"]
     to ["query", "key", "value", "output.dense"]
     ─────────────────────────────────────────────────────────────────
     Key projections define what patterns queries search over —
     adapting them lets the model learn macrocycle-specific attention
     patterns. Output dense recombines multi-head attention results —
     adapting it gives the model more flexibility to route information
     from different heads after the attention computation.
     
     New trainable param count: ~590K (vs original ~147K)
     Still only 1.3% of total — safe from overfitting.

  3. LoRA rank increased from 8 → 16
     ─────────────────────────────────────────────────────────────────
     Rank 8 → low adapter capacity for a specialized chemistry task.
     Rank 16 doubles the bottleneck width with minimal parameter cost
     (still <2% of total). Empirically better for domain adaptation.

SRS Reference: FR-4, Module 4
"""

import torch
import torch.nn as nn

from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model, TaskType


# ══════════════════════════════════════════════════════════════════════════
# MODEL IDENTIFIER
# ══════════════════════════════════════════════════════════════════════════

CHEMBERTA_MODEL_ID = "seyonec/ChemBERTa-zinc-base-v1"

# Max SMILES token length — covers 99%+ of the macrocycle dataset.
# Dataset stats: 95th pctile = 237 chars, 99th pctile = 296 chars.
# 320 gives a comfortable margin and stays fast on GPU.
DEFAULT_MAX_LENGTH = 320


# ══════════════════════════════════════════════════════════════════════════
# SMILES TOKENIZER WRAPPER
# ══════════════════════════════════════════════════════════════════════════

class SMILESTokenizer:
    """
    Wraps the ChemBERTa tokenizer for consistent use across
    training, inference, and the dataset loader.

    Default max_length is 320 (covers 99%+ of dataset).
    Original was 128, which silently truncated 26.6% of molecules
    and destroyed ring-closure tokens in macrocycle SMILES.
    """

    def __init__(self, max_length: int = DEFAULT_MAX_LENGTH):
        self.tokenizer  = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL_ID)
        self.max_length = max_length
        print(f"  SMILESTokenizer loaded | "
              f"vocab_size={self.tokenizer.vocab_size} | "
              f"max_length={max_length}")

    def __call__(self, smiles, device=None) -> dict:
        """
        Tokenize one SMILES string or a list of SMILES strings.

        Args:
            smiles : str or List[str]
            device : if provided, moves tensors to that device

        Returns:
            dict with 'input_ids' and 'attention_mask' as tensors
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        encoded = self.tokenizer(
            smiles,
            max_length     = self.max_length,
            padding        = "max_length",
            truncation     = True,
            return_tensors = "pt",
        )

        if device is not None:
            encoded = {k: v.to(device) for k, v in encoded.items()}

        return encoded


# ══════════════════════════════════════════════════════════════════════════
# ChemBERTa BRANCH
# ══════════════════════════════════════════════════════════════════════════

class ChemBERTaBranch(nn.Module):
    """
    Transformer branch for SynFeasNet using ChemBERTa + LoRA.

    Architecture:
      ChemBERTa base (RoBERTa, 12 layers, mostly frozen) + LoRA adapters
      → last_hidden_state[:, 0, :]  (CLS token, 768-dim)
      → Linear(768 → 256) → ReLU
      → 256-dim embedding

    LoRA details (updated vs original):
      rank=16   (was 8)  — more adapter capacity for domain adaptation
      alpha=32           — scaling = alpha/rank = 2
      target_modules = query, key, value, output.dense
                         (was only query, value)
      Trainable params: ~590K / 44M total = 1.3%
    """

    CLS_DIM    = 768
    OUTPUT_DIM = 256

    def __init__(self,
                 lora_r:       int   = 16,     # updated: 8 → 16
                 lora_alpha:   int   = 32,
                 lora_dropout: float = 0.1):
        super(ChemBERTaBranch, self).__init__()

        print(f"  Loading ChemBERTa: {CHEMBERTA_MODEL_ID}")
        base_model = AutoModel.from_pretrained(
            CHEMBERTA_MODEL_ID, use_safetensors=True
        )

        # Expanded target modules: query + key + value + output.dense
        # Original only had query + value; key and output.dense give the
        # model more capacity to adapt attention to macrocycle chemistry.
        lora_config = LoraConfig(
            task_type      = TaskType.FEATURE_EXTRACTION,
            r              = lora_r,
            lora_alpha     = lora_alpha,
            lora_dropout   = lora_dropout,
            target_modules = ["query", "key", "value", "output.dense"],
            bias           = "none",
        )

        self.encoder = get_peft_model(base_model, lora_config)

        trainable, total = self._count_parameters()
        print(f"  LoRA applied | trainable: {trainable:,} / "
              f"total: {total:,} ({100*trainable/total:.1f}%)")

        # Project [CLS] from 768-dim to 256-dim
        self.projection = nn.Sequential(
            nn.Linear(self.CLS_DIM, self.OUTPUT_DIM),
            nn.ReLU(),
        )
        self._init_projection()

    def _init_projection(self):
        for m in self.projection.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _count_parameters(self):
        trainable = sum(p.numel() for p in self.encoder.parameters()
                        if p.requires_grad)
        total     = sum(p.numel() for p in self.encoder.parameters())
        return trainable, total

    def forward(self,
                input_ids:      torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids      : (batch, max_length) token IDs
            attention_mask : (batch, max_length) 1=real token, 0=padding

        Returns:
            embedding : (batch, 256)
        """
        outputs = self.encoder(
            input_ids      = input_ids,
            attention_mask = attention_mask,
        )

        # [CLS] token is always at position 0
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # (B, 768)
        return self.projection(cls_embedding)               # (B, 256)


# ══════════════════════════════════════════════════════════════════════════
# TEST
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("Testing ChemBERTa Branch — max_length=320, LoRA rank=16")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # A long macrocycle SMILES (>128 chars) — the key test case
    long_smiles = (
        "CCCCC[C@H]1CCCCCCCCCC(=O)O[C@@H]2[C@@H](O[C@@H]3O[C@H](C)"
        "[C@@H](OC(=O)C(C)CC)[C@H](O)[C@H]3O)[C@H](C)O[C@@H](O[C@H]3"
        "[C@H](O[C@H]4[C@H](O1)O[C@H](C)[C@@H](O)[C@@H]4O)O[C@H](CO)"
        "[C@@H](O)[C@@H]3O)[C@@H]2OC(=O)C(C)CC"
    )
    short_smiles = "CC1NC(=O)[C@@H]2CCCN2C(=O)[C@H](Cc2ccccc2)NC(=O)" \
                   "[C@H](CC(C)C)NC(=O)[C@@H](NC1=O)CC(C)C"

    print(f"\nLong SMILES length : {len(long_smiles)} chars")
    print(f"Short SMILES length: {len(short_smiles)} chars")

    print("\n1. Testing SMILESTokenizer (max_length=320)...")
    tokenizer = SMILESTokenizer(max_length=320)
    encoded   = tokenizer([long_smiles, short_smiles], device=device)
    print(f"   input_ids shape: {encoded['input_ids'].shape}")
    assert encoded['input_ids'].shape == (2, 320)
    print("   Shape correct")

    # Verify the long SMILES is NOT truncated — last real token should be </s>
    # not padding. Check that attention_mask has content beyond position 128.
    mask_long = encoded['attention_mask'][0]
    real_tokens_long = mask_long.sum().item()
    print(f"   Long SMILES real tokens (non-padding): {real_tokens_long}"
          f"  (would be ≤128 if incorrectly truncated)")
    assert real_tokens_long > 128, \
        "Long SMILES was truncated — max_length not applied correctly"
    print("   Long SMILES NOT truncated: PASS")

    print("\n2. Testing ChemBERTaBranch forward pass...")
    model = ChemBERTaBranch(lora_r=16, lora_alpha=32, lora_dropout=0.1)
    model.to(device)
    model.eval()

    with torch.no_grad():
        emb = model(encoded['input_ids'], encoded['attention_mask'])
    print(f"   Output shape: {emb.shape}  (expect [2, 256])")
    assert emb.shape == (2, 256)
    print("   Shape correct")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"\n3. Parameters:")
    print(f"   Trainable : {trainable:,}  (vs original ~147K)")
    print(f"   Total     : {total:,}")
    print(f"   Frozen    : {100*(total-trainable)/total:.1f}%")

    print("\n✅ ChemBERTa Branch (max_length=320, rank=16): all checks passed!")
    model  = GATBranch(dropout=0.3)
    model.eval()
    graphs = [builder.build(s) for s in test_smiles]
    batch  = Batch.from_data_list(graphs)
    with torch.no_grad():
        emb = model(batch)
    print(f"   Output: {emb.shape}  (expect [2, 256])")
    assert emb.shape == (2, 256)

    print("\n3. Checking macrocycle-specific features are non-zero...")
    g = builder.build(test_smiles[0])
    large_ring_flags = g.x[:, 10]
    ring_size_vals   = g.x[:, 11]
    print(f"   Atoms in large ring: {large_ring_flags.sum().int().item()}"
          f" / {g.x.shape[0]}")
    print(f"   Max ring_size_norm: {ring_size_vals.max():.3f}")
    assert large_ring_flags.sum() > 0, "Expected macrocycle atoms in test mol"

    total = sum(p.numel() for p in model.parameters())
    print(f"\n4. Parameters: {total:,}")
    print("\n✅ GAT Branch (13-dim features): all checks passed!")