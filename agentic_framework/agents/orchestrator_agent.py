from typing import Dict, List, Optional

from base_agent import AgentMessage, BaseAgent
from llm_provider import LLMConfig
from workspace_manager import WorkspaceManager


class OrchestratorAgent:
    """
    Central coordinator that communicates with the human supervisor and dispatches
    tasks sequentially to Stage 1-4 agents with Human-in-the-Loop approval gates.
    """

    name = "OrchestratorAgent"

    def __init__(
        self,
        workspace: WorkspaceManager,
        llm_config: LLMConfig,
        stage_agents: List[BaseAgent],
    ):
        self.workspace = workspace
        self.llm_config = llm_config
        self.stage_agents: Dict[int, BaseAgent] = {
            agent.stage_number: agent for agent in stage_agents
        }
        self.state: Dict[str, object] = {
            "provider": llm_config.provider,
            "model": llm_config.model,
            "workspace": str(workspace.root),
            "stages": {},
        }

    def run_pipeline(self) -> None:
        print("\n" + "=" * 72)
        print("  RISK ESTIMATION AGENTIC FRAMEWORK")
        print(f"  Provider : {self.llm_config.provider} ({self.llm_config.model})")
        print(f"  Workspace: {self.workspace.root}")
        print("=" * 72)

        stage = 1
        pending_payload: Dict[str, object] = {}
        pending_feedback: Optional[str] = None

        while stage <= 4:
            agent = self.stage_agents[stage]
            print(f"\n{'-' * 72}")
            print(f"[Orchestrator -> {agent.name}] Starting Stage {stage} ")
            print(f"{'-' * 72}")

            request_msg = AgentMessage(
                sender=self.name,
                recipient=agent.name,
                stage=stage,
                payload=pending_payload,
                human_feedback=pending_feedback,
            )
            # Clear one-shot payload/feedback after dispatch
            pending_payload = {}
            pending_feedback = None

            try:
                response_msg = agent.run(request_msg)
            except Exception as exc:
                response_msg = AgentMessage(
                    sender=agent.name,
                    recipient=self.name,
                    stage=stage,
                    status="error",
                    summary=f"Unhandled exception in Stage {stage}: {exc}",
                )

            self._display_stage_result(response_msg)
            self.state["stages"][f"stage_{stage}"] = {
                "agent": agent.name,
                "status": response_msg.status,
                "summary": response_msg.summary,
                "artifacts": response_msg.artifacts,
            }
            self.workspace.save_state(self.state)

            # Human-in-the-Loop Supervision Gate
            decision = self._supervise_stage(stage, response_msg)

            if decision["action"] == "approve":
                stage += 1
            elif decision["action"] == "refine":
                pending_feedback = decision.get("feedback")
                if response_msg.status == "error" and "stderr" in response_msg.payload:
                    stderr_note = f"\nPrevious execution error:\n{response_msg.payload['stderr']}"
                    pending_feedback = (pending_feedback or "Fix the execution error.") + stderr_note
            elif decision["action"] == "fix_in_stage2":
                # Route Stage 3 failures back to Stage 2 for targeted debugging/memory optimization
                failed_map = response_msg.payload.get("failed_techniques", {})
                pending_payload = {
                    "target_technique_ids": list(failed_map.keys()),
                    "error_context_map": failed_map,
                }
                pending_feedback = decision.get("feedback") or (
                    "Fix the runtime or memory errors reported by Stage 3."
                )
                stage = 2
            elif decision["action"] == "edit_manual":
                input(
                    "\n  [Paused] Edit the generated files directly in the workspace, "
                    "then press Enter to approve and proceed to the next stage..."
                )
                stage += 1
            elif decision["action"] == "quit":
                print("\n[Orchestrator] Pipeline paused by supervisor. State saved.")
                return

        print("\n" + "=" * 72)
        print("  ALL 4 STAGES COMPLETED & SUPERVISED SUCCESSFULLY")
        print(f"  Final Report: {self.workspace.stage4_dir / 'final_risk_report.md'}")
        print(f"  Risk Ratings: {self.workspace.stage4_dir / 'final_entity_risk_ratings.csv'}")
        print("=" * 72)

    @staticmethod
    def _display_stage_result(msg: AgentMessage) -> None:
        print(f"\n[{msg.sender} -> Orchestrator] Status: {msg.status.upper()}")
        print(f"Summary: {msg.summary}")
        if msg.artifacts:
            print("Artifacts saved:")
            for artifact in msg.artifacts:
                print(f"  - {artifact}")

        if msg.stage == 3 and msg.payload.get("failed_techniques"):
            print("\nFailed scripts detected:")
            for tech_id, err in msg.payload["failed_techniques"].items():
                print(f"  * {tech_id}: {err[:300]}")

        if msg.stage == 4 and msg.payload.get("consensus_summary_table"):
            print("\nConsensus Summary Table Preview:")
            print(msg.payload["consensus_summary_table"])

    def _supervise_stage(
        self, stage: int, response_msg: AgentMessage
    ) -> Dict[str, Optional[str]]:
        print(f"\n--- SUPERVISION FEEDBACK (Stage {stage}) ---")
        print("  [a] Approve output and continue to next stage")
        print("  [r] Refine / Re-run Stage {} with guidance feedback".format(stage))
        if stage == 3 and response_msg.payload.get("failed_techniques"):
            print("  [f] Send Stage 3 errors back to Stage 2 Agent to patch failing scripts")
        print("  [e] Manually edit workspace artifacts, then continue")
        print("  [q] Quit and save current pipeline state")

        while True:
            choice = input("\nSupervisor choice: ").strip().lower()
            if choice == "a":
                if response_msg.status == "error":
                    confirm = input(
                        "Stage reported an error. Proceed anyway? (y/n): "
                    ).strip().lower()
                    if confirm != "y":
                        continue
                return {"action": "approve"}

            if choice == "r":
                feedback = input(
                    "Enter refinement instructions for this stage (e.g., GPU usage, memory optimization): "
                ).strip()
                return {"action": "refine", "feedback": feedback}

            if choice == "f" and stage == 3 and response_msg.payload.get("failed_techniques"):
                feedback = input(
                    "Optional extra guidance for Stage 2 repair (or press Enter): "
                ).strip()
                return {"action": "fix_in_stage2", "feedback": feedback}

            if choice == "e":
                return {"action": "edit_manual"}

            if choice == "q":
                return {"action": "quit"}

            print("Invalid option. Choose a, r, e, q" + (", or f." if stage == 3 else "."))