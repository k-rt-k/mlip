"""gpu_slot: 1 train + 2 infer slots via flock, on a tmp root."""
import pytest

from autoresearch.gpu_lock import gpu_slot


def test_two_infer_slots_third_times_out(tmp_path):
    with gpu_slot("infer", root=tmp_path), gpu_slot("infer", root=tmp_path):
        with pytest.raises(TimeoutError):
            with gpu_slot("infer", root=tmp_path, timeout=0.1, poll=0.02):
                pass


def test_train_capacity_one_and_independent_of_infer(tmp_path):
    with gpu_slot("train", root=tmp_path):
        with pytest.raises(TimeoutError):
            with gpu_slot("train", root=tmp_path, timeout=0.1, poll=0.02):
                pass
        with gpu_slot("infer", root=tmp_path, timeout=0.1):
            pass


def test_released_on_exit_and_on_exception(tmp_path):
    with gpu_slot("train", root=tmp_path):
        pass
    with pytest.raises(RuntimeError):
        with gpu_slot("train", root=tmp_path, timeout=0.1):
            raise RuntimeError("boom")
    with gpu_slot("train", root=tmp_path, timeout=0.1):
        pass


def test_holder_pid_and_label_written(tmp_path):
    import os
    with gpu_slot("train", root=tmp_path, label="exp1"):
        text = (tmp_path / "autoresearch" / "gpu" / "train-0.lock").read_text()
    assert str(os.getpid()) in text and "exp1" in text


def test_bad_kind(tmp_path):
    with pytest.raises(ValueError):
        with gpu_slot("eval", root=tmp_path):
            pass
