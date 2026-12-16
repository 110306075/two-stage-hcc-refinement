"""Bounded CPU input prefetching with a single inference consumer."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter


@dataclass
class LoadedCase:
    case_id: str
    arrays: tuple
    timings: dict
    started: float
    finished: float


def load_job(job, loader):
    cid, image, mask, probability = job
    timings = {}
    started = perf_counter()
    arrays = loader(image, mask, probability, timings=timings)
    finished = perf_counter()
    timings['input_total'] = finished - started
    return LoadedCase(cid, arrays, timings, started, finished)


def iter_loaded(jobs, loader, prefetch=0):
    """Yield in input order; at most one upcoming scan is loaded concurrently.

    Closing the iterator waits for any running load to finish. GPU inference
    and output writing remain on the consumer thread.
    """
    if prefetch not in (0, 1):
        raise ValueError('prefetch must be 0 or 1')
    if not prefetch:
        for job in jobs:
            yield load_job(job, loader)
        return
    jobs = iter(jobs)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='hcc-loader') as pool:
        first = next(jobs, None)
        if first is None:
            return
        pending = pool.submit(load_job, first, loader)
        try:
            while pending is not None:
                loaded = pending.result()
                job = next(jobs, None)
                pending = pool.submit(load_job, job, loader) if job is not None else None
                yield loaded
                del loaded
        finally:
            if pending is not None:
                pending.cancel()
