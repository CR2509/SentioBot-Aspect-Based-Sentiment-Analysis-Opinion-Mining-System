"""
Configuration Module
====================
Manages environment variables and API keys for the application.
"""

import os
from typing import Optional
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent

# Groq API Configuration
GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"  # Updated: llama3-8b-8192 was decommissioned
GROQ_TIMEOUT = 30  # seconds

# Application Configuration
DEBUG = os.getenv("DEBUG", "False").lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def get_groq_api_key() -> str:
    """
    Get Groq API key from environment variable.
    
    Returns:
        str: API key
        
    Raises:
        ValueError: If API key is not set
    """
    # Check environment variable first (may be set at runtime)
    api_key = os.getenv("GROQ_API_KEY") or GROQ_API_KEY
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY environment variable is not set. "
            "Please set it using: export GROQ_API_KEY=your_key_here"
        )
    return api_key


def validate_config() -> dict:
    """
    Validate configuration and return status.
    
    Returns:
        dict: Configuration status
    """
    status = {
        "groq_api_key_set": GROQ_API_KEY is not None,
        "groq_model": GROQ_MODEL,
        "debug": DEBUG,
    }
    return status
