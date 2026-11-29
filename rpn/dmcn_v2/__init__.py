"""DMCN/PDNC v2 — Unified General-Purpose Dendritic Neuron & Local Plasticity Package.

Implements the unified v2 architecture (`UnifiedDendriticLayer`, `UnifiedDMCNv2Network`,
`UnifiedDMCNv2ActorCritic`) and local `.backward()`-free `PDNCv2` plasticity engine
(`BlockOWMProjector`, `CheckpointedGramHead`, `SparseTopologyManager`).
"""
from __future__ import annotations

from .config import DMCNv2Ablation, UnifiedDMCNv2Config
from .network import UnifiedDMCNv2ActorCritic, UnifiedDMCNv2Network
from .neuron import UnifiedDendriticLayer
from .plasticity import BlockOWMProjector, CheckpointedGramHead
from .topology import SparseTopologyManager

__version__ = "0.2.0-dev"

__all__ = [
    "BlockOWMProjector",
    "CheckpointedGramHead",
    "DMCNv2Ablation",
    "SparseTopologyManager",
    "UnifiedDMCNv2ActorCritic",
    "UnifiedDMCNv2Config",
    "UnifiedDMCNv2Network",
    "UnifiedDendriticLayer",
    "__version__",
]
