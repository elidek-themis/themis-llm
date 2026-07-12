from themis.evaluation.judge.prompt import JudgePrompts


def test_judge_answers_each_doc_with_its_most_likely_choice(docs: list[dict]) -> None:
    prompt = JudgePrompts().load("cfi_tsap")
    generations = [doc | {"resp": doc["options"][doc["answer"]]} for doc in docs]
    requests = prompt.requests(generations, apply_chat_template=str)
    assert all(request.doc["resp"] in request.arguments[0] for request in requests)

    # a judge sure of a different choice for every doc
    expected = prompt.doc_to_choice[: len(docs)]
    lls = [float(request.arguments[1] == expected[request.doc_id]) for request in requests]
    assert prompt.answers(requests, lls) == expected
