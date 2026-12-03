"""LLM-as-judge prompts for faithfulness and citation accuracy, plus mock judges.

With a real provider the judge model reads the excerpts and the answer and
returns a JSON score. In mock mode a lexical rule stands in: a sentence counts
as supported when at least 60% of its content words appear in the excerpt.
That is a weak proxy, so mock answer-quality numbers must be read as a smoke
test of the pipeline, not as quality measurements.
"""

from __future__ import annotations

import json
import re

from aeh.providers import Completion, Message, MockProvider, MockRule, Provider, ToolSpec

from rek.rag import CITATION, Answer, _excerpts
from rek.text import sentences, tokens

FAITHFULNESS_SYSTEM = """You are an evaluation judge for a help-centre assistant.
Given numbered excerpts and an answer, decide for each sentence of the answer whether it is
fully supported by the excerpts. Ignore the citation numbers for this check.
An answer that only says it does not know is fully faithful.
Reply with JSON only: {"score": <supported sentences / total sentences>, "unsupported": ["..."]}"""

CITATION_SYSTEM = """You are an evaluation judge for a help-centre assistant.
For each sentence of the answer, check whether the excerpt(s) it cites in [n] brackets actually
support it. A factual sentence with no citation counts as incorrect.
An answer that only says it does not know scores 1.0.
Reply with JSON only:
{"score": <correctly cited sentences / factual sentences>, "errors": ["..."]}"""

SUPPORT_THRESHOLD = 0.6


def _judge_prompt(answer: Answer) -> str:
    excerpts = "\n\n".join(f"[{i}] {c.text}" for i, (c, _) in enumerate(answer.retrieved, 1))
    return f"<excerpts>\n{excerpts}\n</excerpts>\n\n<answer>{answer.text}</answer>"


def _support(sentence: str, excerpt: str) -> float:
    words = set(tokens(CITATION.sub("", sentence)))
    return len(words & set(tokens(excerpt))) / len(words) if words else 1.0


def _is_abstention(text: str) -> bool:
    return bool(re.search(r"\b(don't|do not) know\b", text, re.I))


def _parse(system: str, messages: list[Message]) -> tuple[dict[int, str], list[str], str]:
    prompt = messages[-1].content
    answer = re.search(r"<answer>(.*?)</answer>", prompt, re.S)
    text = answer.group(1).strip() if answer else ""
    return _excerpts(prompt), sentences(text), text


def mock_faithfulness(system: str, messages: list[Message], tools: list[ToolSpec]) -> Completion:
    excerpts, sents, text = _parse(system, messages)
    if _is_abstention(text) or not sents:
        payload = {"score": 1.0, "unsupported": []}
    else:
        unsupported = [
            s
            for s in sents
            if max((_support(s, e) for e in excerpts.values()), default=0) < SUPPORT_THRESHOLD
        ]
        payload = {"score": round(1 - len(unsupported) / len(sents), 4), "unsupported": unsupported}
    return Completion(json.dumps(payload), [], "mock", 100, 20)


def mock_citations(system: str, messages: list[Message], tools: list[ToolSpec]) -> Completion:
    excerpts, sents, text = _parse(system, messages)
    if _is_abstention(text) or not sents:
        payload = {"score": 1.0, "errors": []}
    else:
        errors = []
        for s in sents:
            cited = [int(n) for n in CITATION.findall(s)]
            ok = bool(cited) and any(
                _support(s, excerpts.get(n, "")) >= SUPPORT_THRESHOLD for n in cited
            )
            if not ok:
                errors.append(s)
        payload = {"score": round(1 - len(errors) / len(sents), 4), "errors": errors}
    return Completion(json.dumps(payload), [], "mock", 100, 20)


def install_mock_judges(provider: MockProvider) -> None:
    if any(r.name == "rag-judge-faithfulness" for r in provider.rules):
        return
    provider.add_rule(
        MockRule(
            "rag-judge-faithfulness", lambda s, m, t: s == FAITHFULNESS_SYSTEM, mock_faithfulness
        )
    )
    provider.add_rule(
        MockRule("rag-judge-citations", lambda s, m, t: s == CITATION_SYSTEM, mock_citations)
    )


def _score(provider: Provider, system: str, answer: Answer) -> float | None:
    completion = provider.complete(
        [Message(role="user", content=_judge_prompt(answer))], system=system, max_tokens=400
    )
    match = re.search(r"\{.*\}", completion.text, re.S)
    try:
        return max(0.0, min(1.0, float(json.loads(match.group(0))["score"]))) if match else None
    except (ValueError, KeyError, TypeError):
        return None


def judge_faithfulness(provider: Provider, answer: Answer) -> float | None:
    if isinstance(provider, MockProvider):
        install_mock_judges(provider)
    return _score(provider, FAITHFULNESS_SYSTEM, answer)


def judge_citations(provider: Provider, answer: Answer) -> float | None:
    if isinstance(provider, MockProvider):
        install_mock_judges(provider)
    return _score(provider, CITATION_SYSTEM, answer)
