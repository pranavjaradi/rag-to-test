import time
from functools import wraps


class TimeUtils:
    @staticmethod
    def time_it(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            result = func(*args, **kwargs)
            end_time = time.perf_counter()
            from src.core.logger import get_logger
            logger = get_logger(__name__)
            logger.info(f"{func.__name__} executed in {end_time - start_time:.4f}s")
            return result

        return wrapper
