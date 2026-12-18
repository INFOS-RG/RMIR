"""
RMI-AGC: Robust Multimodal Intent Recognition with Adaptive Graph Completion for Missing Modalities.

A from-scratch PyTorch implementation of the architecture described in the paper "Robust Multimodal Intent Recognition with Adaptive Graph Completion for Missing Modalities" (Sections 3.1-3.5), covering:

  - modality-specific encoders + modality-masked training      (Sec. 3.2)
  - the heterogeneous-temporal graph                            (Sec. 3.3.1)
  - Adaptive Graph Completion (confidence-aware prediction)     (Sec. 3.3.2)
  - Adaptive Graph Rewiring                                     (Sec. 3.3.3)
  - Modality-Consistent Contrastive Learning (MCCL)             (Sec. 3.4)
  - the combined end-to-end training objective                  (Sec. 3.5)

See README.md for a map from paper section -> module
"""
from .config import RMIAGCConfig, MODALITIES
from .model import RMIAGC

__all__ = ["RMIAGCConfig", "MODALITIES", "RMIAGC"]
__version__ = "0.1.0"
