import numpy as np

from demo_steps.geometry import intrinsics, pixel_grid, unproject
from demo_steps.reveal import back_layer_reveal, outpaint_margins

W, H, F = 80, 60, 70.0
K = intrinsics(F, W, H)


def _translate(tx):
    w2c = np.eye(4)
    w2c[0, 3] = -tx  # camera centre at (+tx, 0, 0)
    return w2c


def test_outpaint_margins_match_hand_parallax():
    m = outpaint_margins(K, W, H, [_translate(0.2), _translate(-0.2)], border_depth=2.0)
    shift = F * 0.2 / 2.0  # 7 px
    assert m["right"] == int(np.ceil(shift)) and m["left"] == int(np.ceil(shift))
    assert m["top"] == 0 and m["bottom"] == 0


def test_back_layer_reveal_is_edge_band_behind_object():
    uv = pixel_grid(H, W)
    obj = (uv[:, 0] >= 30) & (uv[:, 0] < 50) & (uv[:, 1] >= 20) & (uv[:, 1] < 40)
    # SHARP front layer: object at z=1, background z=3 only where visible (nothing behind the object)
    xyz = unproject(uv, np.where(obj, 1.0, 3.0), K)
    radius = np.ones(len(xyz))
    obj_mask = obj.reshape(H, W)
    back_depth = np.full((H, W), 3.0)
    tx = 0.09  # parallax between z=1 and z=3: 70*0.09*(2/3) = 4.2 px
    revealed = back_layer_reveal(xyz, radius, back_depth, obj_mask, K, W, H, [_translate(tx), _translate(-tx)])
    assert revealed.sum() > 0 and not (revealed & ~obj_mask).any()
    vs, us = np.nonzero(revealed)
    dist_to_edge = np.minimum(us - 30, 49 - us)
    assert dist_to_edge.max() <= 5  # only a band of ~parallax width along the vertical edges
    assert revealed[:, 30:35].sum() >= 3 * 20 and revealed[:, 45:50].sum() >= 3 * 20
    assert not revealed[:, 37:43].any()  # interior stays hidden
