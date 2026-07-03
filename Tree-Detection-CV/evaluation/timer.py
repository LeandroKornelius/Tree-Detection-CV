import functools
import time
from contextlib import contextmanager


@contextmanager
def measure_time():
    """
    Context manager for measuring wall-clock execution time.

    Usage
    -----
    with measure_time() as t:
        result = my_algorithm(image)
    print(t.elapsed_s)  # seconds
    """
    class _Timer:
        elapsed_s: float = 0.0

    timer = _Timer()
    t0 = time.perf_counter()
    yield timer
    timer.elapsed_s = round(time.perf_counter() - t0, 4)


def timed(func):
    """
    Decorator that records the last call's duration as func.last_elapsed_s.

    Usage
    -----
    @timed
    def my_function(...): ...

    my_function(...)
    print(my_function.last_elapsed_s)
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        wrapper.last_elapsed_s = round(time.perf_counter() - t0, 4)
        return result

    wrapper.last_elapsed_s = 0.0
    return wrapper
