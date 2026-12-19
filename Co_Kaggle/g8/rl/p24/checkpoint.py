"""Load P24, with the packaged donor bank or an explicit evaluation bank."""

from os import PathLike
from pathlib import Path

from ..p10.checkpoint import load_policy as load_p10
from .model import SimilarityAdaptiveActor


DEFAULT_BANK = Path(__file__).with_name("donor_bank.json")


def load_policy(prior_bank=None, *, exclude_buildings=(), transfer_prior=True, **kwargs):
    if not transfer_prior:
        prior_bank = None
    elif prior_bank is None and DEFAULT_BANK.is_file():
        prior_bank = DEFAULT_BANK
    if isinstance(prior_bank, (str, PathLike)):
        from .prior import DonorBank

        prior_bank = DonorBank.from_json(prior_bank)
    return SimilarityAdaptiveActor(
        load_p10().parent, prior_bank=prior_bank,
        exclude_buildings=exclude_buildings, **kwargs,
    )
