"""Small shared helpers."""

import functools
import logging
import time

log = logging.getLogger(__name__)


def retry(attempts: int = 5, wait_s: float = 10.0):
    """Retry a function on any exception, waiting a little longer after each failure.

    Remote data services (OPeNDAP, REST APIs) occasionally drop connections, so
    every network call in the data pipeline goes through this decorator.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - any network error should be retried
                    if attempt == attempts:
                        raise
                    log.warning("%s failed (%s), retry %d/%d", func.__name__, exc, attempt, attempts - 1)
                    time.sleep(wait_s * attempt)

        return wrapper

    return decorator
