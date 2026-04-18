"""Anthropic Claude API client wrapper with retry logic.

Supports two providers:
- "anthropic": direct Anthropic API (requires ANTHROPIC_API_KEY)
- "bedrock":   AWS Bedrock (requires `pip install 'tfrev[bedrock]'` and AWS creds)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import anthropic
import click

from tfrev.config import TfrevConfig


@dataclass
class APIResponse:
    """Wrapper for Claude API response."""

    content: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str


class ReviewClient:
    """Client for sending review requests to Claude."""

    def __init__(self, config: TfrevConfig):
        self.config = config
        if config.provider == "bedrock":
            self._client: anthropic.Anthropic | anthropic.AnthropicBedrock = _build_bedrock_client(
                config
            )
        else:
            self._client = _build_anthropic_client()

    def review(self, system_prompt: str, user_prompt: str) -> APIResponse:
        """Send a review request to Claude with retry logic."""
        max_retries = 3
        base_delay = 2.0

        for attempt in range(max_retries):
            try:
                response = self._client.messages.create(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )

                # Extract text content
                content = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        content += block.text

                return APIResponse(
                    content=content,
                    model=response.model,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                    stop_reason=response.stop_reason or "unknown",
                )

            except anthropic.RateLimitError as exc:
                if attempt < max_retries - 1:
                    delay = base_delay * (2**attempt)
                    msg = f"Rate limited. Retrying in {delay:.0f}s"
                    click.echo(f"{msg} ({attempt + 2}/{max_retries})...", err=True)
                    time.sleep(delay)
                else:
                    raise RuntimeError("Rate limit exceeded after all retries.") from exc

            except anthropic.InternalServerError as exc:
                # Covers HTTP 529 (overloaded) and other 5xx errors
                if attempt < max_retries - 1:
                    delay = base_delay * (2**attempt)
                    msg = f"API server error. Retrying in {delay:.0f}s"
                    click.echo(f"{msg} ({attempt + 2}/{max_retries})...", err=True)
                    time.sleep(delay)
                else:
                    raise RuntimeError("Claude API server error. Try again later.") from exc

            except anthropic.AuthenticationError as exc:
                raise RuntimeError(_auth_error_message(self.config.provider)) from exc

            except anthropic.PermissionDeniedError as exc:
                raise RuntimeError(_permission_error_message(self.config.provider)) from exc

            except anthropic.APIError as e:
                if attempt < max_retries - 1:
                    delay = base_delay * (2**attempt)
                    click.echo(f"API error: {e}. Retrying in {delay:.0f}s...", err=True)
                    time.sleep(delay)
                else:
                    raise RuntimeError(
                        f"Claude API call failed after {max_retries} attempts: {e}"
                    ) from e

        # Should not reach here, but satisfy type checker
        raise RuntimeError("Unexpected retry loop exit")


def _build_anthropic_client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY environment variable is not set.\n"
            "Get your API key from https://console.anthropic.com/\n"
            "Then set it: export ANTHROPIC_API_KEY=<your-key>\n"
            "Or set provider=bedrock in .tfrev.yaml to use AWS Bedrock instead."
        )
    return anthropic.Anthropic(
        api_key=api_key,
        timeout=anthropic.Timeout(120.0, connect=10.0),
    )


def _build_bedrock_client(config: TfrevConfig) -> anthropic.AnthropicBedrock:
    # AnthropicBedrock needs boto3, which only ships with the `bedrock` extra.
    try:
        bedrock_cls = anthropic.AnthropicBedrock
    except AttributeError as exc:
        raise RuntimeError(
            "AWS Bedrock support is not available in this Anthropic SDK version. "
            "Install it with: pip install 'tfrev[bedrock]'"
        ) from exc

    region = (
        config.aws_region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    )

    try:
        return bedrock_cls(
            aws_region=region,
            aws_profile=config.aws_profile,
            timeout=anthropic.Timeout(120.0, connect=10.0),
        )
    except ImportError as exc:
        # boto3 missing at import time inside the SDK's bedrock module.
        raise RuntimeError(
            "AWS Bedrock support requires boto3. Install it with: pip install 'tfrev[bedrock]'"
        ) from exc


def _auth_error_message(provider: str) -> str:
    if provider == "bedrock":
        return (
            "AWS authentication failed. Check your AWS credentials "
            "(AWS_PROFILE, AWS_ACCESS_KEY_ID/SECRET, or instance role) and that "
            "the target region has Bedrock model access enabled for the "
            "configured model."
        )
    return "Invalid ANTHROPIC_API_KEY. Check your key at https://console.anthropic.com/"


def _permission_error_message(provider: str) -> str:
    if provider == "bedrock":
        return (
            "Permission denied from Bedrock. Verify the IAM principal has "
            "bedrock:InvokeModel on the configured model and that model access "
            "is enabled in the Bedrock console for this region."
        )
    return (
        "API key lacks required permissions. "
        "Check your key's workspace and permissions at https://console.anthropic.com/"
    )
