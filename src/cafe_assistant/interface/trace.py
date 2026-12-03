import json
import re

from cafe_assistant.domain.models import AgentStep, FinalAnswer

_SOURCE = re.compile(r"source: ([^\n(]+?) \(distance: ([\d.]+)\)")


def format_step(step: AgentStep, *, observation_chars: int = 160) -> str:
    lines = [f"--- iteration {step.index} " + "-" * 50]
    decision = step.decision
    if isinstance(decision, FinalAnswer):
        lines.append("DECISION : final answer (enough evidence, stop)")
        return "\n".join(lines)
    reason = step.thought or step.reasoning_excerpt()
    lines.append(f"REASON   : {reason or '(none exposed)'}")
    lines.append(f"ACT      : {decision.name}({json.dumps(decision.arguments)})")
    obs = step.observation
    if obs is not None:
        if obs.is_error:
            lines.append(f"OBSERVE  : [error] {obs.content[:observation_chars]}")
        else:
            sources = _SOURCE.findall(obs.content)
            if sources:
                listed = ", ".join(f"{name.strip()} ({dist})" for name, dist in sources[:5])
                lines.append(f"OBSERVE  : {len(sources)} passages: {listed}")
            else:
                flat = obs.content.replace("\n", " ")
                lines.append(f"OBSERVE  : {flat[:observation_chars]}")
    lines.append("NEXT     : decide again with the new observation in history")
    return "\n".join(lines)
