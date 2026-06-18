import os
import json
import logging
from datetime import datetime
from state import AgentState

logger = logging.getLogger("discharge_agent.logger")

def write_trace_logs(state: AgentState, output_dir: str) -> tuple[str, str]:
    """
    Saves a JSON trace and a readable Markdown trace of the agent's run.
    Returns paths to the saved files.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(output_dir, f"trace_{state.patient_id}_{timestamp}.json")
    md_path = os.path.join(output_dir, f"trace_{state.patient_id}_{timestamp}.md")
    
    # 1. Write JSON trace
    history_data = []
    for entry in state.history:
        history_data.append(entry.model_dump())
        
    trace_data = {
        "patient_id": state.patient_id,
        "timestamp": datetime.now().isoformat(),
        "final_plan": state.plan,
        "conflicts_flagged": state.conflicts,
        "safety_warnings": state.safety_escalations,
        "missing_fields": state.missing_fields,
        "steps_completed": state.iteration,
        "history": history_data
    }
    
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(trace_data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to write JSON trace log: {e}")

    # 2. Write Markdown trace
    md_content = []
    md_content.append(f"# Agent Execution Trace: Patient {state.patient_id}")
    md_content.append(f"**Date/Time of Run**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    md_content.append(f"**Total Iterations**: {state.iteration} / {state.max_iterations}")
    md_content.append("")
    md_content.append("## Summary of Findings")
    md_content.append(f"- **Conflicts Identified**: {len(state.conflicts)}")
    for c in state.conflicts:
        md_content.append(f"  - ⚠️ {c}")
    md_content.append(f"- **Safety Escalations**: {len(state.safety_escalations)}")
    for s in state.safety_escalations:
        md_content.append(f"  - 🚨 {s}")
    md_content.append(f"- **Missing/Pending Fields**: {len(state.missing_fields)}")
    for m in state.missing_fields:
        md_content.append(f"  - 🔍 {m}")
    md_content.append("")
    md_content.append("---")
    md_content.append("")
    md_content.append("## Chronological Step Trace")
    md_content.append("")
    
    for i, entry in enumerate(state.history):
        step_num = entry.step
        md_content.append(f"### Step {step_num}: Action - `{entry.action}`")
        md_content.append(f"> **Reasoning / Thought**:\n> {entry.thought}")
        md_content.append("")
        md_content.append(f"- **Tool Selected**: `{entry.action}`")
        
        # Format arguments
        try:
            args_pretty = json.dumps(json.loads(entry.action_input.replace("'", '"')), indent=2)
        except Exception:
            args_pretty = entry.action_input
            
        md_content.append(f"- **Tool Arguments**:\n```json\n{args_pretty}\n```")
        md_content.append(f"- **Tool Outcome / Result**:\n```text\n{entry.action_result}\n```")
        
        # Display next decision context if applicable
        if i < len(state.history) - 1:
            next_thought = state.history[i+1].thought
            md_content.append(f"- **Next Decision Context**: Evaluated outcomes and planned next action: `{state.history[i+1].action}`.")
        else:
            md_content.append("- **Next Decision Context**: Target state reached. Summary generated. Investigation concluded.")
            
        md_content.append("")
        md_content.append("---")
        md_content.append("")
        
    try:
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_content))
    except Exception as e:
        logger.error(f"Failed to write Markdown trace log: {e}")
        
    return json_path, md_path
