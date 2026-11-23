"""
bedrock.py
----------
Handles all communication with AWS Bedrock.

Uses boto3 to call the Converse API (model-agnostic) with
Claude 3 Sonnet as the default model.

Required AWS setup:
    - AWS credentials configured via ~/.aws/credentials, environment
      variables, or an IAM role.
    - The target Bedrock model must be enabled in your AWS account/region.
"""

from __future__ import annotations

import json
import os
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError

# ── Default model ──────────────────────────────────────────────────────────
# Claude 3 Sonnet is a good balance of quality and cost for this use case.
# Override via the GRADIQ_BEDROCK_MODEL env var if needed.
DEFAULT_MODEL_ID = os.getenv(
    "GRADIQ_BEDROCK_MODEL",
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
)

DEFAULT_REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")


# ──────────────────────────────────────────────────────────────────────────────
# Client factory (cached per process)
# ──────────────────────────────────────────────────────────────────────────────

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = boto3.client("bedrock-runtime", region_name=DEFAULT_REGION)
    return _client


# ──────────────────────────────────────────────────────────────────────────────
# Main generation function
# ──────────────────────────────────────────────────────────────────────────────

def generate_guidance(
    system_prompt: str,
    user_prompt: str,
    model_id: str = DEFAULT_MODEL_ID,
    max_tokens: int = 2048,
    temperature: float = 0.3,
) -> str:
    """
    Send a prompt to AWS Bedrock and return the generated text.

    Parameters
    ----------
    system_prompt : str
        The system-level instructions for the model.
    user_prompt : str
        The user-turn message containing profile + evidence + statistics.
    model_id : str
        Bedrock model identifier. Defaults to Claude 3.5 Sonnet.
    max_tokens : int
        Maximum tokens in the response.
    temperature : float
        Sampling temperature (lower = more deterministic).

    Returns
    -------
    str
        The model's text response, or an error message string.
    """
    client = _get_client()

    try:
        response = client.converse(
            modelId=model_id,
            system=[{"text": system_prompt}],
            messages=[
                {
                    "role": "user",
                    "content": [{"text": user_prompt}],
                }
            ],
            inferenceConfig={
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        )

        # Extract text from the response
        output = response.get("output", {})
        message = output.get("message", {})
        content = message.get("content", [])

        if content and isinstance(content, list):
            text_parts = [block["text"] for block in content if block.get("type") == "text"]
            if text_parts:
                return "\n".join(text_parts)
            # Fallback: some models return content without explicit 'type'
            text_parts = [block.get("text", "") for block in content if "text" in block]
            return "\n".join(text_parts)

        return "No response content received from Bedrock."

    except ClientError as e:
        error_code = e.response["Error"]["Code"]
        error_msg  = e.response["Error"]["Message"]
        if error_code == "AccessDeniedException":
            return (
                "AWS Access Denied: Your credentials do not have permission to call "
                f"Bedrock model '{model_id}'. Check your IAM permissions and that the "
                "model is enabled in your region.\n\n"
                f"Details: {error_msg}"
            )
        elif error_code == "ValidationException":
            return (
                f"Bedrock Validation Error: {error_msg}\n\n"
                "This may mean the model ID is incorrect or the request format is invalid."
            )
        elif error_code == "ThrottlingException":
            return (
                "AWS Bedrock is throttling requests. Please wait a moment and try again.\n\n"
                f"Details: {error_msg}"
            )
        else:
            return f"AWS ClientError ({error_code}): {error_msg}"

    except BotoCoreError as e:
        return (
            f"AWS connection error: {str(e)}\n\n"
            "Check that your AWS credentials and region are configured correctly."
        )

    except Exception as e:
        return f"Unexpected error calling Bedrock: {str(e)}"


# ──────────────────────────────────────────────────────────────────────────────
# Credential / connectivity check (used by the UI to warn users early)
# ──────────────────────────────────────────────────────────────────────────────

def check_bedrock_connectivity(region: str = DEFAULT_REGION) -> tuple[bool, str]:
    """
    Quick non-destructive check: can we reach Bedrock and list models?

    Returns (ok: bool, message: str)
    """
    try:
        mgmt_client = boto3.client("bedrock", region_name=region)
        mgmt_client.list_foundation_models(byOutputModality="TEXT")
        return True, f"AWS Bedrock connected successfully (region: {region})."
    except ClientError as e:
        code = e.response["Error"]["Code"]
        msg  = e.response["Error"]["Message"]
        return False, f"Bedrock connectivity issue ({code}): {msg}"
    except BotoCoreError as e:
        return False, f"AWS connection error: {str(e)}"
    except Exception as e:
        return False, f"Unexpected error: {str(e)}"
