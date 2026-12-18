# Apply after loading the original model definitions, before graph training.
# Documented runtime compatibility fixes; not a new architecture.
from pathlib import Path
import torch

def ensure_image_path():
    src, dst = Path("/content/data/img"), Path("/content/img")
    assert src.is_dir()
    if not dst.exists() and not dst.is_symlink():
        dst.symlink_to(src, target_is_directory=True)
    assert (dst / "74021.png").is_file()

def fixed_edge_forward(self, edge_weights, edge_types):
    output = torch.zeros_like(edge_weights)
    for et in range(4):
        mask = edge_types == et
        if mask.any():
            w = edge_weights[mask].unsqueeze(-1)
            transformed = self.edge_transforms[et](w).squeeze(-1)
            output[mask] = (transformed * self.base_weights[et]).to(output.dtype)
    return output

# In Colab, after original class definitions:
# ensure_image_path()
# LearnableEdgeWeights.forward = fixed_edge_forward
