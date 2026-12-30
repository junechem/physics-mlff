"""The short-range network: a MACE model that starts from the public MACELES-OFF weights.

Its own latent charges are switched off, and the energies of the isolated atoms are kept outside the network:
they are large and would cost single precision its last digits.
"""

import os
from pathlib import Path

import torch

# cuEquivariance compiles its kernels at run time. Without a cache that takes a minute per start, and by default
# it tries several algorithms again for every new system size, which costs 1.6 s each time.
_KERNELS = Path.home() / ".cache/physmlff/kernels"
_KERNELS.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR", str(_KERNELS))
os.environ.setdefault("CUEQUIVARIANCE_OPS_PARALLEL_COMPILE", "1")
os.environ.setdefault("CUEQUIVARIANCE_OPS_U1D_ALGOS", "2")


def _convert(source, device):
    """The same model with NVIDIA cuEquivariance kernels, which are faster.

    MACE's converter always builds a last layer with vector outputs, but the public model has scalars only
    there. The last layer is therefore built as the loaded model has it.
    """
    from mace.cli import convert_e3nn_cueq
    from mace.modules import models

    scalar = source.products[-1].linear.irreps_out.lmax == 0
    original = models.ScaleShiftMACE.__init__

    def patched(self, **kwargs):
        if scalar:
            kwargs["keep_last_layer_irreps"] = False
        original(self, **kwargs)

    models.ScaleShiftMACE.__init__ = patched
    try:
        converted = convert_e3nn_cueq.run(source, device=device, return_model=True)
    finally:
        models.ScaleShiftMACE.__init__ = original
    # The converter only logs weights that it could not transfer, so check that nothing kept its random start.
    before, after = source.state_dict(), converted.state_dict()
    lost = [
        k
        for k in after
        if k in before and "symmetric" not in k and before[k].numel() != after[k].numel()
    ]
    lost += [k for k, _ in converted.named_parameters() if k not in before and "symmetric" not in k]
    if lost:
        raise RuntimeError(f"weights not transferred: {lost}")
    # The Coulomb constant is stored with the model, and the converter replaces it by that of the installed library.
    converted.les.ewald.norm_factor = source.les.ewald.norm_factor
    return converted


def load_base(path, device="cuda", fast=True, own_charges=False):
    """The public network without atomic energies, and those energies (eV) by element.

    Its latent charges are switched off unless ``own_charges``, which gives the model as it was released.
    """
    # TorchScript would compile the model again for every new system size, at up to a minute each.
    torch.jit.set_fusion_strategy([("STATIC", 0), ("DYNAMIC", 0)])
    model = torch.load(path, map_location=device, weights_only=False).float()
    if fast:
        model = _convert(model, device)
    scale = getattr(model, "les_output_scale", 1.0)  # older model files do not have it
    if not own_charges:
        model.les_output_scale = torch.zeros_like(scale) if torch.is_tensor(scale) else 0.0
    energies = model.atomic_energies_fn.atomic_energies
    elements = [int(z) for z in model.atomic_numbers]
    atomic = dict(zip(elements, energies.double().flatten().tolist(), strict=True))
    model.atomic_energies_fn.atomic_energies = torch.zeros_like(energies)
    return model.to(device), atomic


def add_cluster_head(model, base, device="cuda", fast=True):
    """A second set of output layers, for the QM level of our clusters. It starts from the public weights as well.

    The network itself is shared. Everything that does not ask for the second head uses the first one.
    """
    model.cluster_readouts = load_base(base, device, fast)[0].readouts
    return model


def load_fine_tuned(path, base, device="cuda", fast=True):
    """A network trained by one of the training scripts, with everything else that file contains."""
    model, _ = load_base(base, device, fast)
    saved = torch.load(path, map_location=device, weights_only=True)
    if any(k.startswith("cluster_readouts.") for k in saved["state"]):
        add_cluster_head(model, base, device, fast)
    model.load_state_dict(saved["state"])
    return model, saved


def graph(atoms, model):
    """One system as input of the network."""
    from mace.data import AtomicData, config_from_atoms
    from mace.tools import AtomicNumberTable

    table = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    heads = getattr(model, "heads", None) or ["Default"]
    config = config_from_atoms(atoms, head_name=heads[0])
    return AtomicData.from_config(config, z_table=table, cutoff=float(model.r_max), heads=heads)


def atom_energies(model, positions, elements, edges, cluster_head=None):
    """Energy of every atom (eV), the same as the full model without its latent charges, but faster.

    ``elements`` are positions in the model's list of elements, ``edges`` are (sender, receiver). Atoms for which
    ``cluster_head`` is true get their energy from the second head.
    """
    attributes = torch.nn.functional.one_hot(elements, len(model.atomic_numbers)).to(positions)
    vectors = positions[edges[1]] - positions[edges[0]]
    lengths = vectors.norm(dim=1, keepdim=True)
    h = model.node_embedding(attributes)
    angular = model.spherical_harmonics(vectors)
    radial, cutoff = model.radial_embedding(lengths, attributes, edges, model.atomic_numbers)
    head, energy = torch.zeros_like(elements), 0.0
    layers = zip(model.interactions, model.products, model.readouts, strict=True)
    for k, (interaction, product, readout) in enumerate(layers):
        h, skip = interaction(
            node_attrs=attributes,
            node_feats=h,
            edge_attrs=angular,
            edge_feats=radial,
            edge_index=edges,
            cutoff=cutoff,
            first_layer=k == 0,
        )
        h = product(node_feats=h, sc=skip, node_attrs=attributes)
        contribution = readout(h, head)[:, 0]
        if cluster_head is not None:
            second = model.cluster_readouts[k](h, head)[:, 0]
            contribution = torch.where(cluster_head, second, contribution)
        energy = energy + contribution
    return model.scale_shift(energy, head)
