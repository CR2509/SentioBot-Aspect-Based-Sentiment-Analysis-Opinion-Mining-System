"""
Groq API Client
===============
Client for interacting with Groq's free LLM API.
"""

import requests
import time
from typing import Dict, Optional, List
import logging
from config import get_groq_api_key, GROQ_API_URL, GROQ_MODEL, GROQ_TIMEOUT

logger = logging.getLogger(__name__)


class GroqClient:
    """
    Client for Groq API using llama-3.1-8b-instant model.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Groq client.
        
        Args:
            api_key (str, optional): API key. If not provided, reads from env.
        """
        try:
            self.api_key = api_key or get_groq_api_key()
            self.api_url = GROQ_API_URL
            self.model = GROQ_MODEL
            self.timeout = GROQ_TIMEOUT
            self.headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
        except ValueError as e:
            logger.error(f"Failed to initialize Groq client: {e}")
            raise
    
    def chat(self, message: str, system_prompt: Optional[str] = None, 
             conversation_history: Optional[List[Dict]] = None) -> Dict:
        """
        Send a chat message to Groq API and get response.
        
        Args:
            message (str): User's message
            system_prompt (str, optional): System prompt for context
            conversation_history (List[Dict], optional): Previous messages
            
        Returns:
            Dict: Response containing reply, model, and source
            
        Raises:
            Exception: If API call fails
        """
        if not message or not message.strip():
            raise ValueError("Message cannot be empty")
        
        # Build messages array
        messages = []
        
        # Add system prompt if provided
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        # Add conversation history if provided
        if conversation_history:
            messages.extend(conversation_history)
        
        # Add current user message
        messages.append({
            "role": "user",
            "content": message.strip()
        })
        
        # Prepare request payload
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 1024,
            "top_p": 1,
            "stream": False
        }
        
        try:
            start_time = time.time()
            
            logger.info(f"Sending request to Groq API (model: {self.model})")
            
            response = requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                timeout=self.timeout
            )
            
            response_time = time.time() - start_time
            logger.info(f"Groq API response received in {response_time:.2f}s")
            
            # Check for HTTP errors
            response.raise_for_status()
            
            # Parse response
            data = response.json()
            
            # Extract reply from response
            if "choices" in data and len(data["choices"]) > 0:
                reply = data["choices"][0]["message"]["content"]
                
                return {
                    "reply": reply,
                    "model": self.model,
                    "source": "groq-free-api",
                    "response_time_ms": round(response_time * 1000, 2)
                }
            else:
                raise ValueError("Unexpected response format from Groq API")
                
        except requests.exceptions.Timeout:
            logger.error(f"Groq API request timed out after {self.timeout}s")
            raise Exception("Request timed out. Please try again.")
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Groq API request failed: {e}")
            if hasattr(e, 'response') and e.response is not None:
                status_code = e.response.status_code
                try:
                    error_data = e.response.json()
                    error_msg = error_data.get("error", {}).get("message", str(e))
                except:
                    error_msg = e.response.text or str(e)
                
                if status_code == 401:
                    raise Exception("Invalid API key. Please check GROQ_API_KEY.")
                elif status_code == 429:
                    raise Exception("Rate limit exceeded. Please try again later.")
                else:
                    raise Exception(f"API error ({status_code}): {error_msg}")
            else:
                raise Exception(f"Network error: {str(e)}")
                
        except Exception as e:
            logger.error(f"Unexpected error in Groq API call: {e}")
            raise
    
    def is_available(self) -> bool:
        """
        Check if Groq API is available and configured.
        
        Returns:
            bool: True if API is available
        """
        try:
            _ = self.api_key
            return True
        except ValueError:
            return False


# Global client instance (lazy initialization)
_groq_client: Optional[GroqClient] = None


def get_groq_client() -> GroqClient:
    """
    Get or create Groq client instance.
    
    Returns:
        GroqClient: Client instance
        
    Raises:
        ValueError: If API key is not configured
    """
    global _groq_client
    if _groq_client is None:
        _groq_client = GroqClient()
    return _groq_client
