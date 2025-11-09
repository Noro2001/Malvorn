"""
Retry decorators and utilities for handling transient failures.

Useful for network operations, MT5 connections, and external API calls.
"""

import functools
import time
from typing import Any, Callable, Type, TypeVar

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def retry_on_exception(
    max_attempts: int = 3,
    initial_wait: float = 1.0,
    max_wait: float = 10.0,
    exceptions: tuple[Type[Exception], ...] = (Exception,),
) -> Callable[[F], F]:
    """
    Decorator for retrying functions that may raise transient exceptions.
    
    Args:
        max_attempts: Maximum number of retry attempts
        initial_wait: Initial wait time in seconds
        max_wait: Maximum wait time in seconds
        exceptions: Tuple of exception types to catch
        
    Returns:
        Decorated function with retry logic
        
    Example:
        @retry_on_exception(max_attempts=3, exceptions=(ConnectionError,))
        def fetch_data():
            # May raise ConnectionError
            pass
    """
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=initial_wait, max=max_wait),
        retry=retry_if_exception_type(exceptions),
        before_sleep=lambda retry_state: logger.warning(
            f"Retry attempt {retry_state.attempt_number}/{max_attempts} "
            f"after error: {retry_state.outcome.exception()}"
        ),
        reraise=True,
    )


def simple_retry(
    func: F,
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[Type[Exception], ...] = (Exception,),
) -> F:
    """
    Simple retry wrapper without external dependencies.
    
    Args:
        func: Function to wrap
        max_attempts: Maximum number of retry attempts
        delay: Initial delay in seconds
        backoff: Backoff multiplier
        exceptions: Tuple of exception types to catch
        
    Returns:
        Wrapped function
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        attempt = 0
        current_delay = delay
        
        while attempt < max_attempts:
            try:
                return func(*args, **kwargs)
            except exceptions as e:
                attempt += 1
                if attempt >= max_attempts:
                    logger.error(f"Max retry attempts ({max_attempts}) reached for {func.__name__}")
                    raise
                
                logger.warning(
                    f"Attempt {attempt}/{max_attempts} failed for {func.__name__}: {e}. "
                    f"Retrying in {current_delay:.1f}s..."
                )
                time.sleep(current_delay)
                current_delay *= backoff
        
        return None  # Should not reach here
    
    return wrapper  # type: ignore

