"""Extra exercise: web tools, with the search engine and downloads replaced."""
import json
from types import SimpleNamespace
import pytest


def call(name, args):
    return {"id": "a", "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def registry(exercises, support):
    return {schema["function"]["name"]: {
        "schema": schema, "function": exercises[schema["function"]["name"]]
    } for schema in support.WEB_TOOLS}


def run(exercises, registry, name, args, tmp_path):
    return exercises["execute_with_feedback"](
        call(name, args), tmp_path, lambda c, w: exercises["execute_call"](c, w, registry=registry))


def fake_search(results=None, error=None):
    seen = []
    class FakeDDGS:
        def text(self, query, max_results, safesearch):
            seen.append((query, max_results, safesearch))
            if error:
                raise error
            return results
    return FakeDDGS, seen


def test_web_search_results(exercises, monkeypatch, tmp_path):
    fake, seen = fake_search([{"title": "Trafilatura", "href": "https://example.org", "body": "Text"}])
    monkeypatch.setitem(exercises, "DDGS", fake)
    result = exercises["web_search"](tmp_path, "trafilatura", max_results=3)
    assert result == {"results": [
        {"title": "Trafilatura", "url": "https://example.org", "snippet": "Text"}]}
    assert seen == [("trafilatura", 3, "on")]


def test_web_search_failure_is_observation(exercises, registry, monkeypatch, tmp_path):
    fake, _ = fake_search(error=exercises["DDGSException"]("No results found."))
    monkeypatch.setitem(exercises, "DDGS", fake)
    assert "error" in run(exercises, registry, "web_search", {"query": "x"}, tmp_path)


def test_fetch_page_clips_text(exercises, monkeypatch, tmp_path):
    monkeypatch.setitem(exercises, "trafilatura", SimpleNamespace(
        fetch_url=lambda url: "<html>", extract=lambda html: "a" * 4001))
    result = exercises["fetch_page"](tmp_path, "https://example.org")
    assert result == {"url": "https://example.org", "content": "a" * 4000, "truncated": True}


@pytest.mark.parametrize("html,text", [(None, "unused"), ("<html>", None)])
def test_fetch_page_failure_is_observation(exercises, registry, monkeypatch, tmp_path, html, text):
    monkeypatch.setitem(exercises, "trafilatura", SimpleNamespace(
        fetch_url=lambda url: html, extract=lambda html: text))
    assert "error" in run(exercises, registry, "fetch_page", {"url": "https://example.org"}, tmp_path)


def test_fetch_page_rejects_non_web_url(exercises, registry, monkeypatch, tmp_path):
    def fail(url):
        pytest.fail("Invalid URL fetched")
    monkeypatch.setitem(exercises, "trafilatura", SimpleNamespace(fetch_url=fail, extract=fail))
    assert "error" in run(exercises, registry, "fetch_page", {"url": "file:///etc/passwd"}, tmp_path)
