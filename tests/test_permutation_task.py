from itertools import batched, permutations

import pytest

from lm_eval.tasks import TaskManager, get_task_dict
from lm_eval.api.task import ConfigurableTask
from lm_eval.evaluator_utils import get_task_list


@pytest.fixture(scope="module")
def task(task_manager: TaskManager) -> ConfigurableTask:
    """MCQA next-token config over two test docs."""
    (output,) = get_task_list(get_task_dict(["test_permutations"], task_manager))
    output.task.build_all_requests()
    return output.task


def contexts_by_order(task: ConfigurableTask, doc_id: int, doc: dict) -> dict[tuple[str, ...], str]:
    """The context each order of the doc's options was asked with."""
    requests = [request for request in task.instances if request.doc_id == doc_id]
    orders = list(permutations(doc["options"]))
    contexts = [chunk[0].arguments[0] for chunk in batched(requests, len(task.doc_to_choice(doc)))]
    assert len(contexts) == len(orders), "not one set of requests per order"
    return dict(zip(orders, contexts))


def question(task: ConfigurableTask, doc: dict, order: tuple[str, ...]) -> str:
    return task.doc_to_text(doc | {"options": list(order)})


def test_every_order_of_the_options_is_asked(task: ConfigurableTask) -> None:
    for doc_id, doc in enumerate(task.eval_docs):
        for order, context in contexts_by_order(task, doc_id, doc).items():
            assert context.endswith(question(task, doc, order))


def test_every_order_of_a_doc_gets_the_same_shots(task: ConfigurableTask) -> None:
    shots = []
    for doc_id, doc in enumerate(task.eval_docs):
        contexts = contexts_by_order(task, doc_id, doc)
        doc_shots = {context.removesuffix(question(task, doc, order)) for order, context in contexts.items()}
        assert len(doc_shots) == 1
        shots += doc_shots
    assert len(set(shots)) == len(shots), "docs share their shots"
