"""Registry of all per-model PPG / time-series foundation model extractors.

Each model lives in its own focused module under ``backbones/<name>.py`` and exposes:
  - ``DEFAULT_CHECKPOINT`` : default HF hub ID or local weight path
  - ``extract(signals_nct, *, eff_fs, checkpoint, batch_size, device, args)``
    -> ``(embeddings, aux_morphology, extra_meta)``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import (
    anyppg,
    chronos2,
    chronos3,
    mantis,
    mantisv2,
    moment,
    papagei,
    pulseppg,
    timesfm3,
    timestral,
)


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    default_checkpoint: str
    extract_fn: Callable
    family: str
    vitaldb_pretraining_overlap: bool = False
    overlap_warning: str = ''


ENCODER_REGISTRY: dict[str, EncoderSpec] = {
    'papagei': EncoderSpec(
        name='papagei',
        default_checkpoint=papagei.DEFAULT_CHECKPOINT,
        extract_fn=papagei.extract,
        family='ppg_fm',
        vitaldb_pretraining_overlap=True,
        overlap_warning=(
            'WARNING: PaPaGei was self-supervised pretrained on VitalDB (without glucose labels). '
            'Treat VitalDB as unlabeled in-domain pretraining overlap; IPS and MUST are unseen.'
        ),
    ),
    'pulseppg': EncoderSpec(
        name='pulseppg',
        default_checkpoint=pulseppg.DEFAULT_CHECKPOINT,
        extract_fn=pulseppg.extract,
        family='ppg_fm',
        vitaldb_pretraining_overlap=False,
    ),
    'anyppg': EncoderSpec(
        name='anyppg',
        default_checkpoint=anyppg.DEFAULT_CHECKPOINT,
        extract_fn=anyppg.extract,
        family='ppg_fm',
        vitaldb_pretraining_overlap=True,
        overlap_warning=(
            'WARNING: AnyPPG pretraining includes PulseDB (which contains VitalDB & MIMIC subsets, '
            'without glucose labels). Treat VitalDB as potential unlabeled pretraining overlap; '
            'IPS and MUST are unseen.'
        ),
    ),
    'moment': EncoderSpec(
        name='moment',
        default_checkpoint=moment.DEFAULT_CHECKPOINT,
        extract_fn=moment.extract,
        family='ts_encoder',
    ),
    'mantis': EncoderSpec(
        name='mantis',
        default_checkpoint=mantis.DEFAULT_CHECKPOINT,
        extract_fn=mantis.extract,
        family='ts_encoder',
    ),
    'mantisv2': EncoderSpec(
        name='mantisv2',
        default_checkpoint=mantisv2.DEFAULT_CHECKPOINT,
        extract_fn=mantisv2.extract,
        family='ts_encoder',
    ),
    'chronos2': EncoderSpec(
        name='chronos2',
        default_checkpoint=chronos2.DEFAULT_CHECKPOINT,
        extract_fn=chronos2.extract,
        family='ts_forecaster',
    ),
    'chronos3': EncoderSpec(
        name='chronos3',
        default_checkpoint=chronos3.DEFAULT_CHECKPOINT,
        extract_fn=chronos3.extract,
        family='ts_forecaster',
    ),
    'timesfm3': EncoderSpec(
        name='timesfm3',
        default_checkpoint=timesfm3.DEFAULT_CHECKPOINT,
        extract_fn=timesfm3.extract,
        family='ts_forecaster',
    ),
    'timestral': EncoderSpec(
        name='timestral',
        default_checkpoint=timestral.DEFAULT_CHECKPOINT,
        extract_fn=timestral.extract,
        family='ts_forecaster',
    ),
}

SUPPORTED_ENCODERS: tuple[str, ...] = tuple(ENCODER_REGISTRY.keys())
