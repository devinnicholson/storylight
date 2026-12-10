"""Run one story passage through the local Gemma planner."""

import argparse
import asyncio

from storylight.config import Settings
from storylight.live_scene_planner import LiveScenePlannerError, StructuredLiveScenePlanner
from storylight.model_client import ModelUnavailableError, OllamaClient


async def describe(passage: str) -> None:
    settings = Settings(
        _env_file=None,
        model_base_url="http://127.0.0.1:11434",
        model_name="gemma3:1b-it-q4_K_M",
        model_context_tokens=4096,
        model_max_output_tokens=180,
    )
    client = OllamaClient(settings)
    try:
        ready, detail = await client.probe()
        if not ready:
            raise ModelUnavailableError(detail)
        planner = StructuredLiveScenePlanner(client, timeout_seconds=120)
        result = await planner.plan(text=passage, visual_style="cut-paper storybook", seed=42)
    finally:
        await client.client.aclose()
    print(f"Setting    {result.plan.background_prompt}")
    print(f"Focus      {result.plan.focus.prompt}")
    print(f"Accent     {result.plan.accent.prompt}")
    print(f"Planning   {result.wall_ms / 1000:.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("passage", help="A short story passage, 3 to 4000 characters")
    args = parser.parse_args()
    try:
        asyncio.run(describe(args.passage))
    except (LiveScenePlannerError, ModelUnavailableError, ValueError) as exc:
        parser.exit(1, f"Scene planning failed: {exc}\n")


if __name__ == "__main__":
    main()
