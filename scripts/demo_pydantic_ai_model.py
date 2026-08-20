from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai import Agent

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # NOTE: scripts/ 直下のファイルを直接実行してもプロジェクト内 import が解決できるようにする。
    sys.path.insert(0, str(REPO_ROOT))

from dataagent.a.v01.configs import load_model_config

REQUEST_MESSAGE = "Hello. Reply with a short greeting and include the word ok."


def main() -> None:
    load_dotenv()

    model_config = load_model_config()
    agent = Agent(
        model_config.main.build_model(request_timeout_seconds=120),
        instructions="You are a small demo assistant. Keep the answer short and plain.",
    )

    print(f"base_url: {model_config.base_url}")
    print(f"model: {model_config.model_name}")
    print(f"request: {REQUEST_MESSAGE}")

    result = agent.run_sync(REQUEST_MESSAGE)
    usage = result.usage()

    print("\noutput:")
    print(result.output)
    print("\nusage:")
    print(usage)


if __name__ == "__main__":
    main()
