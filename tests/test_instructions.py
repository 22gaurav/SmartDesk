"""Natural-language instructions: rule parser and schema validation of LLM output."""
import pytest

from core.instructions import (OPERATIONS_SCHEMA, Operation, parse_instruction,
                               phrase_to_selector, validate_operations)


def ops(text):
    r = parse_instruction(text)
    assert not r.unparsed, r.unparsed
    return r.operations


def test_example_instruction_from_the_brief():
    o = ops("In this folder, create one folder containing all the applications I made, "
            "another for all my receipts, and another for all document images.")
    assert [x.op for x in o] == ["create_group"] * 3
    assert [x.name for x in o] == ["Applications", "Receipts", "Document Images"]
    assert "application" in o[0].match.categories and "project" in o[0].match.categories
    assert o[1].match.categories == ["receipt"]
    assert o[2].match.categories == ["document_image"]
    assert len({x.batch for x in o}) == 1          # one instruction = one priority batch


@pytest.mark.parametrize("text,op,check", [
    ("Merge the Projects and Applications folders.", "merge_groups",
     lambda o: o.groups == ["Projects", "Applications"]),
    ("Keep screenshots outside all folders.", "exclude",
     lambda o: o.match.categories == ["screenshot"]),
    ("Separate personal and office documents.", "split_group",
     lambda o: o.by == "personal_work" and [s["name"] for s in o.subgroups]
     == ["Personal Documents", "Office Documents"]),
    ("Organize receipts by year.", "split_group",
     lambda o: o.by == "year" and o.groups == ["receipts"]),
    ("Do not move Python files.", "exclude",
     lambda o: {"py", "ipynb"} <= set(o.match.extensions)),
    ("Rename Programming to Development.", "rename_group",
     lambda o: o.groups == ["Programming"] and o.name == "Development"),
    ("put all PDFs into a folder called Reading", "create_group",
     lambda o: o.name == "Reading" and o.match.categories == ["pdf"]),
    ("move python files to Scripts", "create_group",
     lambda o: o.name == "Scripts" and "py" in o.match.extensions),
    ("leave my resume where it is", "exclude", lambda o: o.match.categories == ["resume"]),
    ("Combine Lecture Notes with Coursework into Study", "merge_groups",
     lambda o: o.groups == ["Lecture Notes", "Coursework"] and o.name == "Study"),
    ("sort photos by month", "split_group", lambda o: o.by == "month"),
])
def test_edit_instructions(text, op, check):
    o = ops(text)
    assert len(o) == 1 and o[0].op == op and check(o[0]), o


def test_qualified_and_free_text_selectors():
    s = phrase_to_selector("tax receipts")
    assert s.categories == ["receipt"] and s.keywords == ["tax"]
    s = phrase_to_selector("photos of my trip to goa")
    assert s.categories == ["photo"] and s.keywords == ["trip", "goa"]
    s = phrase_to_selector("anything about the kitchen renovation")
    assert not s.categories and "kitchen" in s.keywords and s.description


def test_unknown_text_is_reported_not_guessed():
    r = parse_instruction("blah blah nonsense")
    assert not r.operations and r.unparsed == ["blah blah nonsense"]


def test_llm_output_is_validated_against_schema():
    data = {"operations": [
        {"op": "create_group", "name": "Bills/../../etc", "categories": ["receipt", "rm -rf"],
         "extensions": [".PDF", "../x"], "keywords": ["Invoice"], "description": "bills"},
        {"op": "shell", "name": "x"},                                      # unknown op
        {"op": "exclude", "name": ""},                                     # selects nothing
        {"op": "rename_group", "groups": ["A"], "name": "CON"},           # reserved name
        {"op": "split_group", "groups": ["Receipts"], "by": "year"},
        "not an object",
    ]}
    valid, problems = validate_operations(data, seq_start=5, source="test")
    assert [o.op for o in valid] == ["create_group", "split_group"]
    c = valid[0]
    assert c.name == "Bills etc"
    assert c.match.categories == ["receipt"] and c.match.extensions == ["pdf"]
    assert c.match.keywords == ["invoice"] and c.seq == 5 and c.batch == 5
    assert len(problems) == 4
    assert validate_operations("nope")[0] == []
    assert set(OPERATIONS_SCHEMA["properties"]["operations"]["items"]["required"]) >= {"op", "name"}


def test_create_group_with_only_a_name_reads_the_name():
    data = {"operations": [
        {"op": "create_group", "name": n, "categories": [], "extensions": [], "keywords": [],
         "description": ""} for n in ("Applications", "Receipts", "Document Images", "Stuff")]}
    valid, problems = validate_operations(data)
    assert [o.match.categories[0] for o in valid] == ["application", "receipt", "document_image"]
    assert len(problems) == 0 or all("Stuff" in p or "4" in p for p in problems)


def test_operation_round_trip():
    o = ops("Organize receipts by year")[0]
    assert Operation.from_dict(o.to_dict()) == o


@pytest.mark.parametrize("text,names", [
    ("I want all the coding things in this document to be in 1 folder, my images in one folder, "
     "document images in another folder, and my job things in another folder",
     ["Code", "Images", "Document Images", "Work"]),
    ("put my screenshots in one folder and my pdfs in another folder called Papers",
     ["Screenshots", "Papers"]),
    ("I want my personal stuff in one folder and office stuff in another folder",
     ["Personal", "Work"]),
])
def test_one_folder_each_lists(text, names):
    r = parse_instruction(text)
    assert not r.unparsed
    assert [o.name for o in r.operations] == names
    assert all(o.op == "create_group" for o in r.operations)
