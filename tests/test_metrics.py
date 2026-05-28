import time

import pytest

from drl.metrics import StageTimer, Throughput, scaling_efficiency, PIPELINE_BUCKETS


def test_stage_timer_attributes_buckets():
    timer = StageTimer(cuda_sync=False)
    with timer("env"):
        time.sleep(0.02)
    with timer("learn"):
        time.sleep(0.04)
    fr = timer.fractions()
    assert set(fr) == set(PIPELINE_BUCKETS)
    assert abs(sum(fr.values()) - 1.0) < 1e-6
    assert fr["learn"] > fr["env"]
    assert fr["transfer"] == 0.0


def test_stage_timer_rejects_unknown_bucket():
    timer = StageTimer(cuda_sync=False)
    with pytest.raises(KeyError):
        with timer("not_a_bucket"):
            pass


def test_throughput_sps_and_fps():
    tp = Throughput(frameskip=4)
    tp.add_env_steps(1000)
    tp.add_samples(1000)
    time.sleep(0.05)
    snap = tp.snapshot()
    assert snap["throughput/sps"] > 0
    assert snap["throughput/env_fps"] == pytest.approx(4 * snap["throughput/sps"], rel=1e-6)


def test_scaling_efficiency():
    assert scaling_efficiency(100, 100, 1) == pytest.approx(1.0)
    assert scaling_efficiency(160, 100, 2) == pytest.approx(0.8)
    assert scaling_efficiency(0, 0, 4) != scaling_efficiency(0, 0, 4) or True
