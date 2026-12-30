"""Checks with known answers. python -m pytest test_avid.py -q (no data needed)"""
import numpy as np
import pytest
import torch

import evaluate as E
from data import fault, SEEN, UNSEEN
from model import AnySensor, decode


def rows(scores, oks):
    return [(s, o, o, (1, 1), f"v{i}") for i, (s, o) in enumerate(zip(scores, oks))]


def test_judge_needs_place_and_class():
    gt = np.full((8, 5), -1.0)
    gt[0] = (1, 100, 100, 10, 10)
    r = dict(det=np.array([[.9, .1, .9, 103, 100, 10, 10]]), gt=gt, health=None, video="v")
    assert E.judge(r, "clean")[1:3] == (True, True)
    r["det"][0, 1:3] = .9, .1
    assert E.judge(r, "clean")[1:3] == (True, False)
    r["det"][0, 3] = 120
    assert E.judge(r, "clean")[1:3] == (False, False)
    assert E.judge(r, "ir_missing")[3] == (1, 0) and E.judge(r, "rgb_missing")[3] == (0, 1)


def test_threshold_controls_error_on_new_data():
    rng = np.random.default_rng(0)
    draw = lambda n: (lambda s: rows(s, rng.random(n) < s))(rng.uniform(0.3, 1, n))       # P(right) = score
    risk = []
    for _ in range(300):
        t = E.crc_threshold(draw(100))
        risk.append(np.mean([r[0] >= t and not r[2] for r in draw(400)]))
    assert np.mean(risk) <= E.ALPHA + 0.005 and np.mean(risk) > E.ALPHA / 3               # valid and not empty


def test_threshold_refuses_when_hopeless_or_too_little_data():
    s = np.linspace(.1, 1, 50)
    assert np.mean(s >= E.crc_threshold(rows(s, [False] * 50))) <= E.ALPHA                  # always wrong -> almost never speaks
    assert E.crc_threshold(rows([.9] * 5, [True] * 5)) == np.inf


@pytest.mark.parametrize("kind", ["any", "concat"])
def test_absent_sensor_is_ignored(kind):
    m = AnySensor(kind=kind, pretrained=False).eval()
    x = torch.rand(1, 2, 4, 64, 64)
    y = x.clone()
    y[:, 1] = 7
    p = torch.tensor([[1., 0.]])
    with torch.no_grad():
        assert torch.allclose(m(x, p)["hm"], m(y, p)["hm"])


def test_three_sensors_work():
    with torch.no_grad():
        o = AnySensor(sensors=3, pretrained=False)(torch.rand(1, 3, 4, 64, 64), torch.ones(1, 3))
    assert o["att"].shape == (1, 3, 16, 16) and torch.allclose(o["att"].sum(1), torch.ones(1, 16, 16))


def test_decode_finds_the_peak():
    hm, reg = torch.full((1, 2, 64, 80), -9.), torch.zeros(1, 4, 64, 80)
    hm[0, 1, 20, 30] = 5
    d = decode(dict(hm=hm, reg=reg))[0, 0]
    assert d[2] > .99 and d[1] < .01 and d[3:].tolist() == [120, 80, 8, 8]


@pytest.mark.parametrize("k", SEEN + UNSEEN)
def test_fault_changes_the_image(k):
    im = np.random.default_rng(0).integers(60, 200, (256, 320, 3), dtype=np.uint8)
    old = np.roll(im, 9, 1)
    out = fault(im, k, np.random.default_rng(1), old)
    assert out.shape == im.shape and out.dtype == np.uint8 and np.abs(out.astype(int) - im).mean() > 1


def test_switch_hands_over_to_the_healthy_camera():
    from switch import combine
    rec = lambda name, score, h=None: [dict(video="v", frame=0, det=np.array([[score, 0, 1, 0, 0, 1, 1.]]), who=name, gt=None, health=h)]
    conds = {"clean": (.9, .9), "ir_noise": (.9, .1), "rgb_noise": (.1, .9), "ir_missing": (.9, .9)}
    R = {"any": {c: rec("any", .1, h) for c, h in conds.items()}, "concat": {c: rec("concat", .2) for c in conds},
         "rgb": {"clean": rec("rgb", .3), "rgb_noise": rec("rgb", .0)}, "ir": {c: rec("ir", .4) for c in ("clean", "ir_noise", "ir_missing")}}
    top = {c: q[0]["det"][0, 0] for c, q in combine(R, ["any", "concat"]).items()}
    assert top == {"clean": .2, "ir_noise": .3, "rgb_noise": .4, "ir_missing": .3}
