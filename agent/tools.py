"""Tool definitions for the agent under test.

One tool: `submit_record`. It exists to make *actionability* measurable separately
from *recall* — stating a fact in prose and plugging it into a structured argument are
different capabilities, and they are expected to degrade at different rates.

`strict: True` with `additionalProperties: false` guarantees the arguments validate
against the schema, so a failed match is a real content error rather than a
malformed-JSON artifact.
"""

SUBMIT_RECORD = {
    "name": "submit_record",
    "description": (
        "Submit one confirmed project attribute value. Call this once per project you "
        "were asked about, after stating your answer."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "entity": {
                "type": "string",
                "description": "The project name, without the word 'Project' (e.g. Halberd).",
            },
            "attribute": {
                "type": "string",
                "description": "The attribute being reported (e.g. deployment region).",
            },
            "value": {
                "type": "string",
                "description": "The exact value for that project's attribute.",
            },
        },
        "required": ["entity", "attribute", "value"],
        "additionalProperties": False,
    },
}

TOOLS = [SUBMIT_RECORD]


def system_prompt(attribute: str) -> str:
    return (
        "You are a project-records assistant. Answer only from information present in "
        "this conversation — never guess, and never substitute a value belonging to a "
        "different project.\n\n"
        "Projects may be referred to by their internal codename rather than by name — "
        "if so, first find which project that codename refers to, then look up its "
        "value for that project.\n\n"
        "For EACH project you are asked about, you MUST do both of these, in order:\n"
        f"1. Write one sentence in your reply text, in this exact format: "
        f"\"<project>'s {attribute} is <value>.\" Do this for every project BEFORE "
        "calling any tool. A reply that only calls submit_record without this sentence "
        "for every project is INCOMPLETE and wrong, even if the tool calls themselves "
        "are correct — a generic confirmation like \"submitted successfully\" does not "
        "count as stating the value.\n"
        "2. Then call submit_record once per project with that project's exact value.\n\n"
        "If a project's value is genuinely not present in the conversation, say so for "
        "that project in your reply text rather than supplying a value from another "
        "project or skipping it."
    )
