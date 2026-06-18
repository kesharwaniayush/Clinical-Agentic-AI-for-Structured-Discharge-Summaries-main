import re
import time
import logging

logger = logging.getLogger("discharge_agent.rate_limiter")

def call_with_retry(fn, max_retries: int = 4, base_delay: float = 5.0):
    """
    Calls fn() with exponential backoff on 429 RESOURCE_EXHAUSTED errors.
    
    - Parses the 'retryDelay' from the API error message when available.
    - Falls back to exponential backoff (5s, 10s, 20s, 40s) otherwise.
    - Raises the last exception if all retries are exhausted.
    - Distinguishes RPM errors (retryable) from RPD daily-cap errors (not retryable today).
    """
    delay = base_delay
    last_exc = None

    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:
            err_str = str(e)
            is_429 = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str

            if not is_429:
                # Non-rate-limit error — don't retry
                raise

            # Detect daily cap (limit: 0) — no point retrying today
            if "limit: 0" in err_str and "PerDay" in err_str:
                logger.error(
                    "Daily quota cap reached (limit: 0). "
                    "Please use a new API key or wait until tomorrow's reset."
                )
                raise

            # Try to extract the suggested retryDelay from the error payload
            suggested = _parse_retry_delay(err_str)
            wait = suggested if suggested else min(delay * (2 ** (attempt - 1)), 60)

            logger.warning(
                f"Rate-limited (429). Attempt {attempt}/{max_retries}. "
                f"Waiting {wait:.0f}s before retry..."
            )
            time.sleep(wait)
            last_exc = e

    raise last_exc

def _parse_retry_delay(err_str: str) -> float | None:
    """Extract 'retryDelay': 'Xs' from the error string if present."""
    match = re.search(r"retryDelay.*?(\d+(?:\.\d+)?)s", err_str)
    if match:
        return float(match.group(1)) + 2  # add 2s buffer
    return None
