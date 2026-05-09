"""
Configuration module for JobScout AI.

Loads all required environment variables using python-dotenv.
All API keys and connection strings are read from the .env file —
nothing is hard-coded in the codebase.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# LLM API keys
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

# Tavily search API key
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

# MongoDB connection settings
MONGODB_URL: str = os.getenv("MONGODB_URL", "")
DATABASE_NAME: str = os.getenv("DATABASE_NAME", "jobscout_db")

# Qdrant vector database (leave empty to use in-memory mode)
QDRANT_URL: str = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY: str = os.getenv("QDRANT_API_KEY", "")
