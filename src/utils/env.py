"""
Environment variable loader for Malvorn.

Loads and validates environment variables from .env file.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_env(env_file: str = ".env") -> None:
    """
    Load environment variables from .env file.
    
    Args:
        env_file: Path to .env file
        
    Raises:
        FileNotFoundError: If .env file not found
    """
    env_path = Path(env_file)
    
    if not env_path.exists():
        logger.warning(f"Environment file not found: {env_file}")
        logger.warning("Some features may not work without proper credentials")
        return
    
    load_dotenv(env_path)
    logger.info(f"Loaded environment variables from {env_file}")


def get_env(key: str, default: Optional[str] = None, required: bool = False) -> Optional[str]:
    """
    Get environment variable with optional default and required check.
    
    Args:
        key: Environment variable name
        default: Default value if not found
        required: If True, raise error if not found
        
    Returns:
        Environment variable value or default
        
    Raises:
        ValueError: If required=True and variable not found
    """
    value = os.getenv(key, default)
    
    if required and value is None:
        raise ValueError(f"Required environment variable not set: {key}")
    
    return value


def get_mt5_credentials() -> dict[str, str]:
    """
    Get MT5 credentials from environment.
    
    Returns:
        Dictionary with MT5 credentials
        
    Raises:
        ValueError: If required credentials are missing
    """
    return {
        "login": get_env("MT5_LOGIN", required=True),
        "password": get_env("MT5_PASSWORD", required=True),
        "server": get_env("MT5_SERVER", required=True),
        "path": get_env("MT5_PATH", default=""),
    }


def get_telegram_credentials() -> Optional[dict[str, str]]:
    """
    Get Telegram credentials from environment.
    
    Returns:
        Dictionary with Telegram credentials or None if not configured
    """
    token = get_env("TELEGRAM_BOT_TOKEN")
    chat_id = get_env("TELEGRAM_CHAT_ID")
    
    if not token or not chat_id:
        return None
    
    return {
        "bot_token": token,
        "chat_id": chat_id,
    }


def get_email_credentials() -> Optional[dict[str, str]]:
    """
    Get email credentials from environment.
    
    Returns:
        Dictionary with email credentials or None if not configured
    """
    smtp_server = get_env("EMAIL_SMTP_SERVER")
    smtp_port = get_env("EMAIL_SMTP_PORT")
    from_email = get_env("EMAIL_FROM")
    password = get_env("EMAIL_PASSWORD")
    to_email = get_env("EMAIL_TO")
    
    if not all([smtp_server, smtp_port, from_email, password, to_email]):
        return None
    
    return {
        "smtp_server": smtp_server,
        "smtp_port": int(smtp_port),
        "from_email": from_email,
        "password": password,
        "to_email": to_email,
    }

