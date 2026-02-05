"""Universal LiteLLM provider for all litellm-supported models."""

import os
from typing import Any

import litellm
from litellm import acompletion

from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest


class LiteLLMProvider(LLMProvider):
    """
    LLM provider using LiteLLM for multi-provider support.
    
    Supports OpenRouter, Anthropic, OpenAI, Gemini, and many other providers through
    a unified interface including:
    - Cloud: OpenAI, Anthropic, Google, Groq, Cohere, Replicate, etc.
    - Local: vLLM, LM Studio, Ollama, LocalAI, Text Generation WebUI
    - Custom: Any OpenAI-compatible API endpoint
    
    Usage:
        # OpenAI-compatible local server
        provider = LiteLLMProvider(
            api_base="http://localhost:8000/v1",
            api_key="not-needed",
            default_model="meta-llama/Llama-3-70b"
        )
        
        # Generic litellm model
        provider = LiteLLMProvider(
            default_model="huggingfaceh4/zephyr-7b-beta"
        )
    """
    
    # Mapping of litellm model patterns to their provider
    # Leave empty to use litellm's automatic detection
    PROVIDER_PATTERNS = {}
    
    def __init__(
        self, 
        api_key: str | None = None, 
        api_base: str | None = None,
        default_model: str = "anthropic/claude-opus-4-5"
        litellm_kwargs: dict | None = None,
    ):
        super().__init__(api_key, api_base)
        self.default_model = default_model
        self.litellm_kwargs = litellm_kwargs or {}
        
        # Set API key environment variable for litellm
        if api_key:
            os.environ.setdefault("OPENAI_API_KEY", api_key)
        
        # Set api_base for litellm
        if api_base:
            litellm.api_base = api_base
        
        # Disable LiteLLM logging noise
        litellm.suppress_debug_info = True
    
    def _prepare_model(self, model: str) -> str:
        """
        Prepare model identifier for litellm.
        
        LiteLLM uses format: provider/model-name
        
        Examples:
            - "anthropic/claude-3-opus-20240229"
            - "openai/gpt-4"
            - "huggingfaceh4/zephyr-7b-beta"
            - "ollama/llama2"
        """
        # If already has provider prefix, return as-is
        if "/" in model:
            return model
        
        # For local/custom endpoints, use openai/ prefix for compatibility
        # This works with vLLM, LM Studio, Ollama (with OpenAI compat)
        if self.api_base:
            return f"openai/{model}"
        
        # Default: try without prefix, litellm will auto-detect
        return model
    
    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs,
    ) -> LLMResponse:
        """
        Send a chat completion request via LiteLLM.
        
        Args:
            messages: List of message dicts with 'role' and 'content'.
            tools: Optional list of tool definitions in OpenAI format.
            model: Model identifier (e.g., 'anthropic/claude-sonnet-4-5').
            max_tokens: Maximum tokens in response.
            temperature: Sampling temperature.
            **kwargs: Additional litellm parameters.
        
        Returns:
            LLMResponse with content and/or tool calls.
        """
        model = model or self.default_model
        model = self._prepare_model(model)
        
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **self.litellm_kwargs,
        }
        
        # Pass api_base directly for custom endpoints
        if self.api_base:
            kwargs["api_base"] = self.api_base
        
        # Don't pass api_key if using custom endpoint (may not be needed)
        if self.api_key and not self.api_base:
            kwargs["api_key"] = self.api_key
        
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        
        try:
            response = await acompletion(**kwargs)
            return self._parse_response(response)
        except Exception as e:
            # Return error as content for graceful handling
            return LLMResponse(
                content=f"Error calling LLM: {str(e)}",
                finish_reason="error",
            )
    
    def _parse_response(self, response: Any) -> LLMResponse:
        """Parse LiteLLM response into our standard format."""
        choice = response.choices[0]
        message = choice.message
        
        tool_calls = []
        if hasattr(message, "tool_calls") and message.tool_calls:
            for tc in message.tool_calls:
                # Parse arguments from JSON string if needed
                args = tc.function.arguments
                if isinstance(args, str):
                    import json
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                
                tool_calls.append(ToolCallRequest(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                ))
        
        usage = {}
        if hasattr(response, "usage") and response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        
        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason or "stop",
            usage=usage,
        )
    
    def get_default_model(self) -> str:
        """Get the default model."""
        return self.default_model
