"""Neuronpedia API client for browsing and fetching SAE features.

Supports:
- Query features by model/layer/sae_set/feature_id
- Load features via SAELens
- Map between Neuronpedia URLs and SAELens identifiers
"""

from dataclasses import dataclass
from typing import Optional
import requests

NEURONPEDIA_API = "https://neuronpedia.org/api"


@dataclass
class NeuronpediaFeature:
    """A single SAE feature from Neuronpedia."""
    model: str
    layer: str
    sae_set: str
    feature_id: int
    description: Optional[str] = None
    max_activating_examples: list = None
    auto_interp_explanation: Optional[str] = None

    @property
    def url(self) -> str:
        return f"https://neuronpedia.org/{self.model}/{self.layer}-{self.sae_set}/{self.feature_id}"

    @classmethod
    def from_api(cls, model: str, layer_sae: str, feature_id: int):
        """Fetch feature from Neuronpedia API."""
        resp = requests.get(
            f"{NEURONPEDIA_API}/feature/{model}/{layer_sae}/{feature_id}"
        )
        resp.raise_for_status()
        data = resp.json()

        layer, sae_set = layer_sae.split("-", 1)
        return cls(
            model=model,
            layer=layer,
            sae_set=sae_set,
            feature_id=feature_id,
            description=data.get("description"),
            max_activating_examples=data.get("activations", [])[:5],
            auto_interp_explanation=data.get("explanations", [None])[0],
        )


# ── Known SAE sets on Neuronpedia ──

NEURONPEDIA_SAE_SETS = {
    "gpt2-small": {
        "sae": ["res-jb", "attn-out", "mlp-out", "res-jb-kk"],
        "url": "https://neuronpedia.org/gpt2-small/{layer}-{set}/{feature}",
    },
    "gemma-2-2b": {
        "sae": ["res", "attn-out", "mlp-out", "transcoder"],
        "url": "https://neuronpedia.org/gemma-2-2b/{layer}-{set}/{feature}",
    },
    "gemma-2-9b": {
        "sae": ["res", "attn-out", "mlp-out", "transcoder"],
        "url": "https://neuronpedia.org/gemma-2-9b/{layer}-{set}/{feature}",
    },
    "llama3-8b": {
        "sae": ["llamascope", "res"],
        "url": "https://neuronpedia.org/llama3-8b/{layer}-{set}/{feature}",
    },
    "qwen3-8b": {
        "sae": ["qwenscope"],
        "url": "https://neuronpedia.org/qwen3-8b/{layer}-{set}/{feature}",
    },
}


def load_sae_from_neuronpedia(
    saelens_release: str,
    sae_id: str,
    device: str = "cpu",
):
    """Load a SAE whose weights are listed on Neuronpedia via SAELens.

    Args:
        saelens_release: SAELens release name (e.g., 'gpt2-small-res-jb')
        sae_id: Hook point ID (e.g., 'blocks.8.hook_resid_pre')
        device: Torch device

    Returns:
        (sae, cfg_dict, sparsity)
    """
    from sae_lens import SAE

    return SAE.from_pretrained(
        release=saelens_release,
        sae_id=sae_id,
        device=device,
    )
