# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""Scene-linear pictures: ACEScg or linear sRGB in, the same space out.

As LTX Inpaint Still (ltxis_worker/hdr.py), after LTX's native HDR path: the model works on ACEScct values, with
the VAE at float32. ACEScct takes ACEScg from 0 up to about 222. The green under the mask stays its display
value, because that is what the LoRA was trained on. Constants are AMPAS S-2016-001; the matrices are the ones
ltx_core uses (colour-science, Bradford).
"""

from __future__ import annotations

import numpy as np

AS_IS = "as_is"
ACESCG = "acescg"
SRGB_LINEAR = "srgb_linear"
LINEAR_SPACES = (ACESCG, SRGB_LINEAR)
SPACES = (AS_IS, *LINEAR_SPACES)  # in the order of the plugin's Input Color

_A_LIN = 10.5402377416545
_B_LIN = 0.0729055341958355
_X_BRK = 0.0078125
_Y_BRK = 0.155251141552511
_LOG_M = 17.52
_LOG_B = 9.72

ACESCG_TO_SRGB = np.array([[1.70505099265798, -0.621792120657, -0.08325887200098],
                           [-0.13025641750704, 1.1408047365754, -0.01054831906836],
                           [-0.02400335680462, -0.12896897606497, 1.15297233286959]], np.float32)
SRGB_TO_ACESCG = np.array([[0.61309740240119, 0.33952314618411, 0.04737945141471],
                           [0.07019372246958, 0.91635387905734, 0.01345239847307],
                           [0.02061559288223, 0.10956977293814, 0.86981463417964]], np.float32)


def to_acescct(linear: np.ndarray, space: str) -> np.ndarray:
    """Scene-linear in `space` -> ACEScct, 0 to 1. Negative values go to 0, as in LTX's own loader."""
    acescg = linear @ SRGB_TO_ACESCG.T if space == SRGB_LINEAR else linear
    x = np.clip(np.nan_to_num(acescg.astype(np.float32)), 0.0, None)
    log_part = (np.log2(np.maximum(x, 1e-12)) + _LOG_B) / _LOG_M
    return np.clip(np.where(x > _X_BRK, log_part, _A_LIN * x + _B_LIN), 0.0, 1.0).astype(np.float32)


def from_acescct(acescct: np.ndarray, space: str) -> np.ndarray:
    """ACEScct -> scene-linear in `space`."""
    ct = np.clip(acescct.astype(np.float32), 0.0, 1.0)
    acescg = np.where(ct > _Y_BRK, np.power(2.0, ct * _LOG_M - _LOG_B), (ct - _B_LIN) / _A_LIN).astype(np.float32)
    return acescg @ ACESCG_TO_SRGB.T if space == SRGB_LINEAR else acescg


def for_model(picture: np.ndarray, space: str) -> np.ndarray:
    """(N,H,W,3) in `space` -> what the model is shown, 0 to 1. A frame at a time: a long range is gigabytes."""
    out = np.empty(picture.shape, np.float32)
    for i, frame in enumerate(picture):
        out[i] = to_acescct(frame, space) if space in LINEAR_SPACES else np.nan_to_num(frame.astype(np.float32)).clip(0.0, 1.0)
    return out


def from_model(made: np.ndarray, space: str) -> np.ndarray:
    """The model's picture back in `space`."""
    if space not in LINEAR_SPACES:
        return made
    out = np.empty(made.shape, np.float32)
    for i, frame in enumerate(made):
        out[i] = from_acescct(frame, space)
    return out
