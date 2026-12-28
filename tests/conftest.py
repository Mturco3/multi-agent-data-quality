"""Shared test setup: no test may reach a real model."""

import os

os.environ["OPENAI_API_KEY"] = "test-key"
os.environ["LOGFIRE_SEND"] = "0"

from pydantic_ai import models

models.ALLOW_MODEL_REQUESTS = False
