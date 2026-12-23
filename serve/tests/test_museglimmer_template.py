"""Muse Glimmer's render against transformers' apply_chat_template: the date line, fixed or the day's, and the schema of a
JSON response format."""
from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from serve.models import Dialect
from serve.models.museglimmer import MuseGlimmer

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
# transformers' apply_chat_template(messages, add_generation_prompt=True, current_date="2026-01-02")
HF = '<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-01-02.\n\nReasoning strength: 512.\n\nUse the appropriate recipient for each message:\n\n- "self": private reasoning and tool planning.\n- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>hi<|eot|><|start|>assistant'


class DateLine(unittest.TestCase):
    def render(self, **kwargs):
        return MuseGlimmer().template(TEMPLATE).render([{"role": "user", "content": "hi"}], **kwargs)

    def test_openai_date_is_per_request_and_independent_of_effort(self):
        d = MuseGlimmer()
        template = d.template(TEMPLATE)

        def render(**options):
            req = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": options}
            messages, tools, kwargs = d.openai_to_messages(req)
            return template.render(messages, tools=tools, **d.template_kwargs(kwargs))

        with patch("serve.models.museglimmer.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 2)
            self.assertEqual(render(), HF)
            clock.now.return_value = datetime(2026, 1, 3)
            self.assertEqual(render(current_date="2026-01-02", reasoning_effort="high"),
                             HF.replace("strength: 512", "strength: 256"))
            for options in ({}, {"current_date": None}):
                self.assertEqual(render(**options), HF.replace("2026-01-02", "2026-01-03"))

    def test_only_glimmer_reads_the_date_and_only_as_a_date(self):
        for value in ("2026-02-29", "20260102", "2026-01-02\nother", "", True, 1, [], {}):
            req = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"current_date": value}}
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "current_date"):
                    MuseGlimmer().openai_to_messages(req)
                self.assertNotIn("current_date", Dialect().openai_to_messages(req)[2])

    def test_a_named_date_renders_as_transformers_does(self):
        self.assertEqual(self.render(current_date="2026-01-02"), HF)

    def test_without_one_the_day_is_written(self):
        self.assertEqual(self.render(), HF.replace("2026-01-02", datetime.now().strftime("%Y-%m-%d")))


class JsonFormat(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"z": {"type": "string", "description": "upper case, é <b>"}, "a": {"type": "integer"}},
              "required": ["z", "a"], "additionalProperties": False}
    # what transformers' apply_chat_template(..., response_format={"type": "json_schema", "json_schema": {...}}) adds
    LINE = ("In your final response to the user's latest message the output must adhere to the following json schema: "
            '{"type": "object", "properties": {"z": {"type": "string", "description": "upper case, é <b>"}, "a": {"type": "integer"}}, '
            '"required": ["z", "a"], "additionalProperties": false}')

    def test_the_system_message_states_the_schema(self):
        d, user = MuseGlimmer(), [{"role": "user", "content": "hi"}]
        named = {"type": "json_schema", "json_schema": {"name": "w", "schema": self.SCHEMA}}
        for effort, strength in ((None, "512"), ("low", "8")):
            kw = d.template_kwargs({"current_date": "2026-01-02", **({"reasoning_effort": effort} if effort else {}), **d.format_kwargs(named)})
            want = HF.replace("Reasoning strength: 512.", f"{self.LINE}\n\nReasoning strength: {strength}.")
            self.assertEqual(d.template(TEMPLATE).render(user, **kw), want)
        for other in (None, {"type": "text"}, {"type": "json_object"}):      # the template has words for a schema alone
            self.assertEqual(d.format_kwargs(other), {})



class NamedResults(unittest.TestCase):
    def setUp(self):
        self.d = MuseGlimmer()
        self.chat = [
            {"role": "user", "content": "Look up a and b."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": k, "function": {"name": "lookup_" + k, "arguments": "{}"}} for k in ("a", "b")]},
            {"role": "tool", "content": "B_TICKET", "tool_call_id": "b"}]

    def check_b(self, messages):
        self.assertEqual("lookup_b", messages[-1]["name"])
        rendered = self.d.template(TEMPLATE).render(messages)
        self.assertIn('<tool_output name="lookup_b">\nB_TICKET', rendered)
        self.assertNotIn('_call_id', str(messages))

    def test_partial_chat(self):
        import copy
        before = copy.deepcopy(self.chat)
        self.check_b(self.d.openai_to_messages({"messages": self.chat})[0])
        self.assertEqual(before, self.chat)
        self.assertNotIn("name", Dialect().openai_to_messages({"messages": self.chat})[0][-1])

    def test_partial_responses(self):
        from serve.api.responses import input_messages
        items = [self.chat[0]]
        items.extend({"type": "function_call", "call_id": k, "name": "lookup_" + k, "arguments": "{}"} for k in ("a", "b"))
        items.append({"type": "function_call_output", "call_id": "b", "output": "B_TICKET"})
        self.check_b(input_messages({"input": items}, named_results=self.d.named_tool_results))

    def test_partial_messages(self):
        from serve.frontend import anthropic_to_messages
        turns = [self.chat[0], {"role": "assistant", "content": [
            {"type": "tool_use", "id": k, "name": "lookup_" + k, "input": {}} for k in ("a", "b")]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b", "content": "B_TICKET"}]}]
        self.check_b(anthropic_to_messages({"messages": turns}, named_results=self.d.named_tool_results)[0])

    def test_complete_reversed_same_as_legacy_order(self):
        self.chat.append({"role": "tool", "content": "A_TICKET", "tool_call_id": "a"})
        before = Dialect().openai_to_messages({"messages": self.chat})[0]
        after = self.d.openai_to_messages({"messages": self.chat})[0]
        template = self.d.template(TEMPLATE)
        self.assertEqual(template.render(before, current_date="2026-12-22"),
                         template.render(after, current_date="2026-12-22"))
        self.assertEqual([m["name"] for m in after[-2:]], ["lookup_a", "lookup_b"])

    def test_ambiguous_id_never_gets_another_functions_name(self):
        self.chat[-1]["tool_call_id"] = "absent"
        self.assertEqual("tool", self.d.openai_to_messages({"messages": self.chat})[0][-1]["name"])
        self.chat[-1]["tool_call_id"] = self.chat[1]["tool_calls"][0]["id"] = "b"
        self.assertEqual("tool", self.d.openai_to_messages({"messages": self.chat})[0][-1]["name"])



if __name__ == "__main__":
    unittest.main()
