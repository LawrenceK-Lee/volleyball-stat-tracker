import numpy as np

from vst.contact_type import (ATTACK, FREE_BALL, HIT, TIP, ContactFeatures, ContactTypeModel,
                              arm_features, classify_rules, jump_height)

FPS = 30.0
BOX_H = 200.0


def kp(lw, rw, nose=(100, 50), lsh=(80, 80), rsh=(120, 80)):
    k = np.zeros((17, 3))
    k[0] = (*nose, 0.9)
    k[5] = (*lsh, 0.9)
    k[6] = (*rsh, 0.9)
    k[9] = (*lw, 0.9)
    k[10] = (*rw, 0.9)
    return k


def test_arm_features():
    one = arm_features([kp(lw=(70, 120), rw=(130, 10))], BOX_H)
    assert one == (1.0, 0.0, 0.0)
    two = arm_features([kp(lw=(95, 20), rw=(115, 20))], BOX_H)
    assert two == (0.0, 1.0, 0.0)
    plat = arm_features([kp(lw=(98, 160), rw=(104, 162))], BOX_H)
    assert plat == (0.0, 0.0, 1.0)
    assert all(np.isnan(arm_features([], BOX_H)))


def test_jump_vs_run_toward_net():
    # running toward the net (feet move up the image linearly) is not a jump
    run = {f: 800 - 4.0 * (f - 100) for f in range(70, 131)}
    assert jump_height(run, BOX_H, 100, FPS) < 0.02
    # same run with a jump bump of 60 px at the contact
    jump = {f: y - 60 * max(0.0, 1 - abs(f - 100) / 10) for f, y in run.items()}
    assert jump_height(jump, BOX_H, 100, FPS) > 0.25


def test_rules():
    hit = ContactFeatures(jump=0.3, one_hand_overhead=1, two_hand_overhead=0, platform=0, out_speed=18)
    assert classify_rules(hit)[:2] == (ATTACK, HIT)
    # jumping attacker who softly tips over the block: still an attack, subtype tip
    tip = ContactFeatures(jump=0.3, one_hand_overhead=1, two_hand_overhead=0, platform=0, out_speed=5,
                          landing_from_net=1.5)
    assert classify_rules(tip)[:2] == (ATTACK, TIP)
    free = ContactFeatures(jump=0.0, one_hand_overhead=0, two_hand_overhead=0, platform=1, out_speed=7)
    assert classify_rules(free)[0] == FREE_BALL
    overhead_free = ContactFeatures(jump=0.02, one_hand_overhead=0, two_hand_overhead=1, platform=0, out_speed=6)
    assert classify_rules(overhead_free)[0] == FREE_BALL
    no_pose_fast = ContactFeatures(out_speed=20)
    assert classify_rules(no_pose_fast)[:2] == (ATTACK, HIT)
    no_pose_slow = ContactFeatures(out_speed=5)
    assert classify_rules(no_pose_slow)[0] == FREE_BALL


def test_model_trains_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    feats, labels = [], []
    for _ in range(60):
        feats.append(ContactFeatures(jump=rng.uniform(0.2, 0.4), one_hand_overhead=1, two_hand_overhead=0,
                                     platform=0, out_speed=rng.uniform(14, 25)))
        labels.append("attack:hit")
        feats.append(ContactFeatures(jump=rng.uniform(0.2, 0.4), one_hand_overhead=1, two_hand_overhead=0,
                                     platform=0, out_speed=rng.uniform(3, 7), landing_from_net=rng.uniform(0.5, 3)))
        labels.append("attack:tip")
        feats.append(ContactFeatures(jump=rng.uniform(0, 0.04), one_hand_overhead=0, two_hand_overhead=0,
                                     platform=1, out_speed=rng.uniform(4, 9)))
        labels.append("free_ball")
    m = ContactTypeModel.train(feats, labels)
    p = tmp_path / "m.joblib"
    m.save(p)
    m2 = ContactTypeModel.load(p)
    tip = ContactFeatures(jump=0.3, one_hand_overhead=1, two_hand_overhead=0, platform=0, out_speed=5,
                          landing_from_net=1.0)
    assert m2.predict(tip)[:2] == ("attack", "tip")
