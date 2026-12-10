import sys
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv

from agents import (
    OrchestratorAgent,
    Stage1SchemaAgent,
    Stage2CodeGenAgent,
    Stage3ExecutorAgent,
    Stage4AnalystAgent,
)
from llm_provider import DEFAULT_MODELS, LLMConfig, LLMFactory
from workspace_manager import WorkspaceManager


PROVIDER_MENU = {
    "1": "gemini",
    "2": "chatgpt",
    "3": "copilot",
    "4": "claude",
    "openai": "chatgpt",
    "anthropic": "claude",
}


def load_settings_file(filename: str = "settings.txt") -> tuple[Dict[str, str], Optional[Path]]:
    """Load key: value parameters from settings.txt if present."""
    candidates = [
        Path.cwd() / filename,
        Path(__file__).resolve().parent / filename,
    ]
    settings_path: Optional[Path] = next((p for p in candidates if p.is_file()), None)
    if settings_path is None:
        return {}, None

    parsed: Dict[str, str] = {}
    for raw_line in settings_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        # Split on the first ':' only so Windows drive letters (e.g. C:\...) stay intact
        key, value = line.split(":", 1)
        cleaned_key = key.strip().lower()
        cleaned_val = value.strip().strip('"').strip("'")
        if cleaned_val:
            parsed[cleaned_key] = cleaned_val

    return parsed, settings_path


def prompt_user_setup() -> tuple[LLMConfig, WorkspaceManager]:
    settings, settings_path = load_settings_file("settings.txt")

    if settings_path is not None:
        print("Framework Setup ")
        print(f"Loaded configuration from: {settings_path}\n")
    else:
        print("Framework Setup\n")

    # 1. Resolve Provider
    raw_provider = settings.get("provider", "").strip().lower()
    provider = PROVIDER_MENU.get(raw_provider, raw_provider)
    if provider not in DEFAULT_MODELS:
        if raw_provider:
            print(f"Unsupported provider '{settings.get('provider')}' in settings.txt.")
        print("Select AI Model Provider:")
        print(f"  1. Gemini   (default: {DEFAULT_MODELS['gemini']})")
        print(f"  2. ChatGPT  (default: {DEFAULT_MODELS['chatgpt']})")
        print(f"  3. Copilot  (default: {DEFAULT_MODELS['copilot']})")
        print(f"  4. Claude   (default: {DEFAULT_MODELS['claude']})")

        provider = ""
        while provider not in DEFAULT_MODELS:
            raw = input("\nEnter choice (1-4 or provider name): ").strip().lower()
            provider = PROVIDER_MENU.get(raw, raw)
            if provider not in DEFAULT_MODELS:
                print("Please select 1, 2, 3, or 4.")

    # 2. Resolve Model ID
    default_model = DEFAULT_MODELS[provider]
    if "model" in settings and settings["model"].strip():
        model_id = settings["model"].strip()
    elif settings_path is not None and "provider" in settings:
        model_id = default_model
    else:
        custom_model = input(
            f"Model ID for {provider} [press Enter for '{default_model}']: "
        ).strip()
        model_id = custom_model or default_model

    # 3. Resolve Workspace Path
    workspace_path = settings.get("workspace", "").strip().strip('"').strip("'")
    if not workspace_path:
        workspace_path = input(
            "\nDefine workspace folder path (e.g., ./my_risk_workspace): "
        ).strip().strip('"').strip("'")
        while not workspace_path:
            workspace_path = input("Workspace folder path cannot be empty: ").strip().strip('"').strip("'")

    # 4. Resolve Dataset Description / Metadata Path (file or directory)
    description_path = (
        settings.get("metadata")
        or settings.get("description")
        or settings.get("metadata_path")
        or settings.get("description_path")
        or ""
    ).strip().strip('"').strip("'")

    if not description_path:
        description_path = input(
            "Path to dataset description / metadata file or folder: "
        ).strip().strip('"').strip("'")

    while not Path(description_path).expanduser().exists():
        print(f"Path not found: {description_path}")
        description_path = input(
            "Enter valid dataset description file or folder path: "
        ).strip().strip('"').strip("'")

    # 5. Resolve Raw Dataset Directory
    default_data_dir = str(Path(workspace_path).expanduser().resolve() / "00_input" / "data")
    configured_data_dir = (
        settings.get("dataset")
        or settings.get("data_dir")
        or settings.get("dataset_dir")
        or ""
    ).strip().strip('"').strip("'")

    if configured_data_dir:
        data_dir = configured_data_dir
    elif settings_path is not None:
        data_dir = ""
    else:
        data_dir = input(
            f"Path to raw dataset files directory [Enter for '{default_data_dir}']: "
        ).strip().strip('"').strip("'")

    if settings_path is not None:
        print(f"  Provider : {provider}")
        print(f"  Model    : {model_id}")
        print(f"  Workspace: {workspace_path}")
        print(f"  Metadata : {description_path}")
        print(f"  Dataset  : {data_dir or default_data_dir}\n")

    llm_config = LLMConfig(provider=provider, model=model_id)
    workspace = WorkspaceManager(
        workspace_root=workspace_path,
        description_path=description_path,
        data_dir=data_dir or None,
    )
    return llm_config, workspace


def main() -> None:
    load_dotenv()

    try:
        llm_config, workspace = prompt_user_setup()
        llm_factory = LLMFactory(llm_config)
        # Validate API credentials immediately before starting Stage 1
        llm_factory.create_session()
    except Exception as exc:
        print(f"\n[Setup Error] {exc}", file=sys.stderr)
        sys.exit(1)

    stage_agents = [
        Stage1SchemaAgent(workspace=workspace, llm_factory=llm_factory),
        Stage2CodeGenAgent(workspace=workspace, llm_factory=llm_factory),
        Stage3ExecutorAgent(workspace=workspace),
        Stage4AnalystAgent(workspace=workspace, llm_factory=llm_factory),
    ]

    orchestrator = OrchestratorAgent(
        workspace=workspace,
        llm_config=llm_config,
        stage_agents=stage_agents,
    )
    orchestrator.run_pipeline()


if __name__ == "__main__":
    main()