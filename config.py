import os
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Setup console logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("discharge_agent.config")

# Model configuration
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_RATE_LIMIT_DELAY = float(os.environ.get("GEMINI_RATE_LIMIT_DELAY", "5"))
MOCK_OFFLINE = os.environ.get("MOCK_OFFLINE", "false").lower() in ("1", "true", "yes")

def validate_environment() -> bool:
    """
    Verifies that the Gemini API key is set in the environment.
    """
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        logger.error("Environment Validation Failed: GEMINI_API_KEY or GOOGLE_API_KEY is not set.")
        logger.error("Please create a '.env' file in the root workspace directory with 'GEMINI_API_KEY=your_key'.")
        return False
    logger.info("Environment validated successfully: Gemini API key detected.")
    return True
