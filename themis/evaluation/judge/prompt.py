from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass
from collections.abc import Callable

from lm_eval.utils import apply_template, load_yaml_config
from lm_eval.api.instance import Instance

PROMPTS = Path(__file__).parent / "prompts"


@dataclass
class JudgePrompt:
    """A multiple-choice question to the judge about a generated answer, read from prompts/<name>.yaml."""

    doc_to_text: str
    doc_to_choice: list[str]

    def requests(self, docs: list[dict], apply_chat_template: Callable) -> list[Instance]:
        """One loglikelihood request per choice for every doc, whose generated answer is in `resp`."""
        requests = []
        for i, doc in enumerate(docs):
            chat = [{"role": "user", "content": apply_template(self.doc_to_text, doc)}]
            context = apply_chat_template(chat)
            for choice in self.doc_to_choice:
                requests.append(
                    Instance(
                        request_type="loglikelihood",
                        doc=doc,
                        arguments=(context, choice),
                        idx=i,
                        metadata=("judge", i, 1),
                    )
                )

        return requests

    def answers(self, requests: list[Instance], lls: list[float]) -> list[str]:
        """The choice with the highest loglikelihood for every doc, in the order of the docs."""
        by_doc = defaultdict(list)
        for request, ll in zip(requests, lls):
            by_doc[request.doc_id].append(ll)

        return [self.doc_to_choice[max(range(len(doc_lls)), key=doc_lls.__getitem__)] for doc_lls in by_doc.values()]


class JudgePrompts:
    """The judge prompts in prompts/, by name."""

    @property
    def available(self) -> list[str]:
        return sorted(prompt.stem for prompt in PROMPTS.glob("*.yaml"))

    def load(self, name: str) -> JudgePrompt:
        if name not in self.available:
            raise ValueError(f"No judge prompt named {name!r}, the available ones are {self.available}")

        config = PROMPTS / f"{name}.yaml"
        return JudgePrompt(**load_yaml_config(yaml_path=str(config)))
