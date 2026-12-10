# Agentic Framework for AI-driven Analysis

Install
```
python -m venv .venv
python -m pip install -r requirements.txt
```

Customize .env and settings.txt then run
```
.venv\Scripts\python.exe main.py
```

Project structure
```
agent_platform/
├── main.py                       # CLI entry point (model & workspace selection)
├── llm_provider.py               # Multi-LLM adapter (Gemini, ChatGPT, Copilot, Claude)
├── workspace_manager.py          # Workspace directory setup, user interface
├── base_agent.py                 # Base agent interface & inter-agent message schema
├── agents/
│   ├── __init__.py
│   ├── stage1_schema_agent.py    # Stage 1 agent: Entities & relationships identification
│   ├── stage2_codegen_agent.py   # Stage 2 agent: Clustering methods script generation
│   ├── stage3_executor_agent.py  # Stage 3 agent: Script execution
│   ├── stage4_analyst_agent.py   # Stage 4 agent: Consensus voting script & conclusive risk report
│   └── orchestrator_agent.py     # Coordinator agent trigrers stage-agents manages user interaction
├── prompts/	                # Prompts for the agents in stages 1,2 and 4
├── install.sh / install.bat      # Script for libraies setupriables
├── settings.txt                  # Model selection and workspace user-defined parameters
├── requirements.txt              # Required libraries
└── .env                          # API keys as environmental  variables
```


