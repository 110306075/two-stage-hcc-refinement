import threading
from contextlib import closing

import pytest

from hcc_refinement.execution import iter_loaded


def jobs(n):
    return [(str(i), i, None, None) for i in range(n)]


def test_prefetch_order_and_bound():
    second_started = threading.Event()
    release = threading.Event()
    calls = []

    def loader(image, mask, probability, timings):
        calls.append(image)
        if image == 1:
            second_started.set()
            assert release.wait(5)
        return (image,)

    with closing(iter_loaded(jobs(4), loader, 1)) as it:
        try:
            assert next(it).case_id == '0'
            assert second_started.wait(5)
            assert calls == [0, 1]
        finally:
            release.set()
        assert [x.case_id for x in it] == ['1', '2', '3']
    assert calls == [0, 1, 2, 3]


def test_sequential_and_invalid_depth():
    calls = []

    def loader(image, mask, probability, timings):
        calls.append(image)
        return (image,)

    with closing(iter_loaded(jobs(3), loader)) as it:
        assert next(it).arrays == (0,)
        assert calls == [0]
        assert next(it).arrays == (1,)
    assert calls == [0, 1]
    with pytest.raises(ValueError):
        list(iter_loaded(jobs(2), loader, 2))


def test_prefetch_failure_propagates():
    def loader(image, mask, probability, timings):
        if image == 1:
            raise RuntimeError('input failed')
        return (image,)

    with closing(iter_loaded(jobs(3), loader, 1)) as it:
        assert next(it).case_id == '0'
        with pytest.raises(RuntimeError, match='input failed'):
            next(it)


def test_empty_input():
    assert list(iter_loaded([], None, 1)) == []
