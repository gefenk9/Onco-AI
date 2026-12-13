import os
import json
import boto3
from botocore.config import Config
from openai import AzureOpenAI
import anthropic
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

# --- Configuration ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "azure_openai").lower()  # "azure_openai", "bedrock", "bedrock_openai", or "anthropic"

# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
OPEN_AI_MODEL = os.getenv("OPEN_AI_MODEL", "o1")

# AWS Bedrock Configuration
AWS_REGION = os.getenv("AWS_REGION", "eu-west-1")
BEDROCK_MODEL = os.getenv("BEDROCK_MODEL", "eu.anthropic.claude-sonnet-4-6")
# OpenAI models on Bedrock (provider "bedrock_openai"), through the global cross-Region
# inference profile ID. IT enabled them for the account in il-central-1, not eu-west-1.
BEDROCK_OPENAI_MODEL = os.getenv("BEDROCK_OPENAI_MODEL", "global.openai.gpt-5.4")
BEDROCK_OPENAI_REGION = os.getenv("BEDROCK_OPENAI_REGION", "il-central-1")

# Anthropic Configuration
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20240620")

# The same settings for every provider, so runs on different models compare fairly:
# no temperature (reasoning models reject it, so every model runs at its default)
# and at least MIN_TOKENS (reasoning counts toward the limit). The temperature argument is ignored.
MIN_TOKENS = 16000

# The model each provider calls, to label results
MODELS = {
    "azure_openai": OPEN_AI_MODEL,
    "bedrock": BEDROCK_MODEL,
    "bedrock_openai": BEDROCK_OPENAI_MODEL,
    "anthropic": ANTHROPIC_MODEL,
}

_azure_openai_client = None
_bedrock_clients = {}
_anthropic_client = None


def get_azure_openai_client():
    """Initializes and returns an Azure OpenAI client."""
    global _azure_openai_client
    if _azure_openai_client is None:
        if not AZURE_OPENAI_API_KEY:
            raise ValueError(
                "AZURE_OPENAI_API_KEY not found. Please set it in your .env file or environment variables."
            )
        if not AZURE_OPENAI_ENDPOINT:
            raise ValueError(
                "AZURE_OPENAI_ENDPOINT not found. Please set it in your .env file or environment variables."
            )
        try:
            _azure_openai_client = AzureOpenAI(
                api_key=AZURE_OPENAI_API_KEY, azure_endpoint=AZURE_OPENAI_ENDPOINT, api_version=AZURE_OPENAI_API_VERSION
            )
            print("Azure OpenAI client initialized.")
        except Exception as e:
            print(f"Error initializing Azure OpenAI client: {e}")
            raise
    return _azure_openai_client


def get_bedrock_client(region="eu-west-1"):
    """Initializes and returns a Bedrock runtime client for the region, one per region."""
    if region not in _bedrock_clients:
        try:
            _bedrock_clients[region] = boto3.client(
                # Long answers (the top 20 lists) can take minutes; the default 60 second wait cuts them off
                'bedrock-runtime', region_name=region, config=Config(read_timeout=600)
            )
        except Exception as e:
            print(f"Error initializing AWS Bedrock client: {e}")
            raise
    return _bedrock_clients[region]


def get_anthropic_client():
    """Initializes and returns an Anthropic client."""
    global _anthropic_client
    if _anthropic_client is None:
        if not ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY not found. Please set it in your .env file or environment variables.")
        try:
            _anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            print("Anthropic client initialized.")
        except Exception as e:
            print(f"Error initializing Anthropic client: {e}")
            raise
    return _anthropic_client


def invoke_llm(
    system_prompt: str,
    user_prompt_text: str,
    max_tokens: int,
    temperature: float,
    provider_override: str = None,  # Optionally override LLM_PROVIDER from env # type: ignore
):
    """
    Invokes the configured LLM (Azure OpenAI, Bedrock, or direct Anthropic) and returns the text response.
    Returns the LLM's text response or an error message string starting with "ERROR:".
    """
    current_provider = (provider_override or LLM_PROVIDER).lower()

    try:
        if current_provider == "azure_openai":
            client = get_azure_openai_client()

            messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt_text}]  # type: ignore

            response = client.chat.completions.create(
                model=OPEN_AI_MODEL, messages=messages, max_completion_tokens=max(max_tokens, MIN_TOKENS)  # type: ignore
            )

            if response.choices and len(response.choices) > 0 and response.choices[0].message.content:
                return response.choices[0].message.content
            return f"ERROR: Could not extract LLM response content from Azure OpenAI. Response: {response}"

        elif current_provider == "bedrock":
            client = get_bedrock_client()
            messages = [{"role": "user", "content": [{"type": "text", "text": user_prompt_text}]}]
            request_body = {
                "system": system_prompt,
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max(max_tokens, MIN_TOKENS),
                "messages": messages,
            }
            response = client.invoke_model(
                modelId=BEDROCK_MODEL,
                body=json.dumps(request_body),
            )
            response_body_text = response['body'].read().decode('utf-8')
            response_body_json = json.loads(response_body_text)
            if (
                response_body_json.get("content")
                and len(response_body_json["content"]) > 0
                and "text" in response_body_json["content"][0]
            ):
                return response_body_json["content"][0]['text']
            return f"ERROR: Could not extract LLM response content from Bedrock. Response: {response_body_json}"

        elif current_provider == "bedrock_openai":
            # Same AWS credentials as "bedrock", but in BEDROCK_OPENAI_REGION and through the Converse API,
            # because OpenAI models on Bedrock do not accept InvokeModel. No temperature:
            # reasoning models reject it. Reasoning counts toward maxTokens, so allow at least 16000.
            client = get_bedrock_client(BEDROCK_OPENAI_REGION)
            response = client.converse(
                modelId=BEDROCK_OPENAI_MODEL,
                system=[{"text": system_prompt}],
                messages=[{"role": "user", "content": [{"text": user_prompt_text}]}],
                inferenceConfig={"maxTokens": max(max_tokens, MIN_TOKENS)},
            )
            content = response.get("output", {}).get("message", {}).get("content", [])
            text = "".join(block["text"] for block in content if "text" in block)
            if text:
                return text
            return f"ERROR: Could not extract LLM response content from Bedrock OpenAI. Stop reason: {response.get('stopReason')}"

        elif current_provider == "anthropic":
            client = get_anthropic_client()
            messages = [{"role": "user", "content": [{"type": "text", "text": user_prompt_text}]}]

            # anthropic 1.x no longer takes temperature, and current models reject it.
            # Current models think before answering, and the thinking counts toward
            # max_tokens, so allow at least 16000 and read the text block, not the first block.
            response = client.messages.create(
                model=ANTHROPIC_MODEL,
                system=system_prompt,
                messages=messages,  # type: ignore
                max_tokens=max(max_tokens, MIN_TOKENS),
            )
            text = "".join(block.text for block in response.content if block.type == "text")
            if text:
                return text
            return f"ERROR: Could not extract LLM response content from Anthropic. Stop reason: {response.stop_reason}"
        else:
            return f"ERROR: Unknown LLM provider '{current_provider}'. Choose 'azure_openai', 'bedrock', 'bedrock_openai', or 'anthropic' in LLM_PROVIDER env var."
    except Exception as e:
        return f"ERROR: LLM invocation failed for provider '{current_provider}'. Exception: {e}"
