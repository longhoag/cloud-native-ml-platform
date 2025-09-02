"""
Configuration management
"""

import os
from typing import Dict, Any

class Config:
    """Application configuration"""
    
    def __init__(self):
        self.env = os.getenv("ENV", "development")
        self.api_key = os.getenv("API_KEY")
        self.database_url = os.getenv("DATABASE_URL")
    
    def get_config(self) -> Dict[str, Any]:
        """Get configuration dictionary"""
        return {
            "env": self.env,
            "api_key": self.api_key,
            "database_url": self.database_url
        }
