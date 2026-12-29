"""Step 4: have an LLM write a memo using ONLY the facts we give it."""
import json
import os
import re

import anthropic

MODEL = "claude-haiku-5-5"

SYSTEM = """You write short credit memos for a loan officer.
Rules:
- Use only the facts in the JSON. Never add numbers, industry statistics or borrower details.
- Factors are patterns the model found, not causes. Do not say they cause default.
- Do not approve or decline the loan. A person decides.
- Under 150 words, with these headings: Summary, Main risk drivers, Offsetting factors, Questions for the borrower."""


def write_memo(result):
    if not os.getenv("ANTHROPIC_API_KEY"):
        return template_memo(result)
    reply = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=1500, system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps(result)}])
    return "".join(b.text for b in reply.content if b.type == "text")


def template_memo(result):
    """Plain fallback so the app works without an API key."""
    lines = [f"- {f['factor']}: {f['value']} ({f['effect']})" for f in result["top_factors"]]
    return (f"[No API key, so this is a template, not AI]\n\n"
            f"Estimated default risk: {result['default_probability_pct']}% "
            f"(average: {result['average_default_pct']}%)\n\n" + "\n".join(lines))


def unsupported_numbers(memo, result):
    """Flag numbers in the memo that were not in the input. A first filter, not proof."""
    def numbers(text):
        return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    return sorted(numbers(memo) - numbers(json.dumps(result)))
