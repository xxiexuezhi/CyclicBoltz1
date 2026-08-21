# encoder_ncaa_multimer.py
#
# CyclicBoltz1 encoder for ncAA-containing cyclic peptide–protein complexes.
#
# Design:
#   - starts from encoders_ncaa.py so all ncAA-specific atom/token encoders are preserved;
#   - keeps linear relative positional encoding for the protein/receptor chain(s);
#   - applies cyclic relative positional encoding only to the cyclic peptide chain;
#   - supports repeated residue_index values used by modified / non-canonical residues;
#   - keeps the RelativePositionEncoder parameterization identical to the original
#     encoder, so existing CyclicBoltz1 checkpoints remain shape-compatible.
#
# Assumption (same as the current encoders_multimer.py):
#   the cyclic peptide is the LAST chain in the token ordering.
#
# If desired, a batch may alternatively provide:
#   feats["cyclic_asym_id"]  -> shape [B] or [B, 1]
# to explicitly identify the cyclic peptide chain.

import torch
from torch.nn import Module
from torch.nn.functional import one_hot

# Preserve all ncAA-specific encoders/classes from the existing implementation.
from .encoders_ncaa import *  # noqa: F401,F403
from boltz.model.modules.utils import LinearNoBias


def cyclic_offset_with_modified_aa_multimer(residue_index: torch.Tensor) -> torch.Tensor:
    """Return signed cyclic residue offsets for a single ncAA peptide chain.

    Parameters
    ----------
    residue_index : torch.Tensor
        1D tensor containing the residue indices for the tokens of ONE chain.
        Modified residues may occupy multiple tokens and therefore may have
        repeated residue_index values.

    Returns
    -------
    torch.Tensor
        [N_token, N_token] signed cyclic offset matrix.

    Notes
    -----
    We use ``unique_consecutive`` rather than ``unique`` so the logical residue
    order follows the token order. All tokens belonging to the same modified
    residue receive the same logical residue position.
    """
    if residue_index.ndim != 1:
        raise ValueError(
            f"residue_index must be 1D for one chain, got {residue_index.shape}"
        )

    # Map repeated token-level residue indices to logical residue positions.
    _, inverse = torch.unique_consecutive(residue_index, return_inverse=True)
    n_res = int(inverse.max().item()) + 1 if inverse.numel() else 0

    if n_res == 0:
        return residue_index.new_zeros((0, 0))

    logical = torch.arange(n_res, device=residue_index.device, dtype=torch.long)

    # Signed linear offset: i - j
    offset = logical[:, None] - logical[None, :]

    # Shortest distance around a ring.
    abs_offset = offset.abs()
    wrapped = n_res - abs_offset
    use_wrapped = wrapped < abs_offset

    # Preserve the sign convention used by the current CyclicBoltz1 encoder:
    # when the wrapped route is shorter, flip the direction.
    cyclic = torch.where(use_wrapped, -wrapped, abs_offset)
    cyclic = cyclic * torch.sign(offset)

    # Expand logical-residue offsets back to token-level offsets.
    return cyclic[inverse][:, inverse]


class RelativePositionEncoder(Module):
    """Relative position encoder for an ncAA cyclic peptide–protein complex.

    Protein/receptor chain(s): standard linear residue offsets.
    Cyclic peptide chain: cyclic residue offsets with support for repeated
    residue indices caused by modified/non-canonical amino-acid tokenization.

    The output feature size and LinearNoBias layer are unchanged from the
    original Boltz/CyclicBoltz1 RelativePositionEncoder, allowing the same
    trained checkpoint weights to be loaded.
    """

    def __init__(self, token_z, r_max=32, s_max=2):
        super().__init__()
        self.r_max = r_max
        self.s_max = s_max
        self.linear_layer = LinearNoBias(
            4 * (r_max + 1) + 2 * (s_max + 1) + 1,
            token_z,
        )

    @staticmethod
    def _get_cyclic_asym_id(feats, batch_index: int):
        """Get the cyclic peptide chain ID.

        Priority:
          1) feats["cyclic_asym_id"], when supplied;
          2) asym_id of the final token, matching encoders_multimer.py.
        """
        if "cyclic_asym_id" in feats:
            value = feats["cyclic_asym_id"]
            if torch.is_tensor(value):
                if value.ndim == 0:
                    return value
                if value.ndim == 1:
                    return value[batch_index]
                return value[batch_index, 0]
            return torch.as_tensor(
                value, device=feats["asym_id"].device
            )

        return feats["asym_id"][batch_index, -1]

    def forward(self, feats):
        residue_index = feats["residue_index"]
        asym_id = feats["asym_id"]

        b_same_chain = torch.eq(
            asym_id[:, :, None],
            asym_id[:, None, :],
        )
        b_same_residue = torch.eq(
            residue_index[:, :, None],
            residue_index[:, None, :],
        )
        b_same_entity = torch.eq(
            feats["entity_id"][:, :, None],
            feats["entity_id"][:, None, :],
        )

        # ---------------------------------------------------------------
        # 1. Start from the standard LINEAR relative encoding everywhere.
        # ---------------------------------------------------------------
        d_residue = torch.clip(
            residue_index[:, :, None]
            - residue_index[:, None, :]
            + self.r_max,
            0,
            2 * self.r_max,
        )

        # ---------------------------------------------------------------
        # 2. Replace ONLY the cyclic peptide intra-chain block with
        #    ncAA-aware cyclic offsets.
        #
        # This is the key combination of:
        #   encoders_ncaa.py     -> repeated residue-index handling
        #   encoders_multimer.py -> only peptide chain is cyclic
        # ---------------------------------------------------------------
        batch_size = residue_index.shape[0]

        for b in range(batch_size):
            cyclic_chain_id = self._get_cyclic_asym_id(feats, b)
            peptide_mask = asym_id[b] == cyclic_chain_id
            peptide_token_idx = torch.nonzero(
                peptide_mask, as_tuple=False
            ).squeeze(-1)

            if peptide_token_idx.numel() == 0:
                continue

            peptide_residue_index = residue_index[b, peptide_token_idx]

            cyclic_offset = cyclic_offset_with_modified_aa_multimer(
                peptide_residue_index
            )

            # Keep the same categorical range expected by one_hot.
            cyclic_offset = torch.clamp(
                cyclic_offset + self.r_max,
                0,
                2 * self.r_max,
            ).to(d_residue.dtype)

            # Patch the peptide x peptide block without assuming that each
            # residue corresponds to exactly one token.
            rows = peptide_token_idx[:, None].expand(
                -1, peptide_token_idx.numel()
            )
            cols = peptide_token_idx[None, :].expand(
                peptide_token_idx.numel(), -1
            )
            d_residue[b, rows, cols] = cyclic_offset

        # Different chains use the dedicated "different chain" bucket.
        d_residue = torch.where(
            b_same_chain,
            d_residue,
            torch.zeros_like(d_residue) + 2 * self.r_max + 1,
        )
        a_rel_pos = one_hot(
            d_residue.long(),
            2 * self.r_max + 2,
        )

        # Token-relative encoding is unchanged from Boltz/CyclicBoltz1.
        d_token = torch.clip(
            feats["token_index"][:, :, None]
            - feats["token_index"][:, None, :]
            + self.r_max,
            0,
            2 * self.r_max,
        )
        d_token = torch.where(
            b_same_chain & b_same_residue,
            d_token,
            torch.zeros_like(d_token) + 2 * self.r_max + 1,
        )
        a_rel_token = one_hot(
            d_token.long(),
            2 * self.r_max + 2,
        )

        # Chain-relative encoding is unchanged.
        d_chain = torch.clip(
            feats["sym_id"][:, :, None]
            - feats["sym_id"][:, None, :]
            + self.s_max,
            0,
            2 * self.s_max,
        )
        d_chain = torch.where(
            b_same_chain,
            torch.zeros_like(d_chain) + 2 * self.s_max + 1,
            d_chain,
        )
        a_rel_chain = one_hot(
            d_chain.long(),
            2 * self.s_max + 2,
        )

        p = self.linear_layer(
            torch.cat(
                [
                    a_rel_pos.float(),
                    a_rel_token.float(),
                    b_same_entity.unsqueeze(-1).float(),
                    a_rel_chain.float(),
                ],
                dim=-1,
            )
        )
        return p
