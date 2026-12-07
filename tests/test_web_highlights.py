"""Exercise the JavaScript served by the UI, when Node.js is available."""

import json
import re
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from chat_with_pdf.web import create_app

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is needed for UI JavaScript tests")


@pytest.fixture
def ui_script():
    page = TestClient(create_app()).get("/").text
    return re.search(r"<script>(.*?)</script>", page, re.S).group(1)


def run_script(ui_script, code):
    result = subprocess.run([NODE, "-e", ui_script + "\n" + code], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


@pytest.mark.parametrize(("excerpt", "query", "expected"), [
    ("Leave, LEAVE and leaves.", "leave LEAVE", "<mark>Leave</mark>, <mark>LEAVE</mark> and leaves."),
    ("Meals cost INR 1200.", "meals 1200", "<mark>Meals</mark> cost INR <mark>1200</mark>."),
    ("A meal, not mealtime.", "[meal]+.*", "A <mark>meal</mark>, not mealtime."),
    ("Nothing matches.", "unknown", "Nothing matches."),
    ("Plain text.", "?!", "Plain text."),
    ('<img src=x onerror="alert(1)"> & text', 'img', '&lt;<mark>img</mark> src=x onerror=&quot;alert(1)&quot;&gt; &amp; text'),
    ("<leave>", "lt", "&lt;leave&gt;"),
])
def test_highlight_excerpt(ui_script, excerpt, query, expected):
    code = f"console.log(JSON.stringify(highlightExcerpt({json.dumps(excerpt)}, {json.dumps(query)})));"
    assert run_script(ui_script, code) == expected


def test_ask_renders_highlights_and_escapes_other_response_fields(ui_script):
    code = r'''
const answer = {innerHTML: ""};
global.document = {getElementById: id => id === "q" ? {value: "meal"} : answer};
global.fetch = async () => ({ok: true, json: async () => ({
  provider: "<local>", answer: "<script>bad()</script>",
  citations: [{page: 2, score: 0.5, excerpt: "A MEAL & <img>"}]
})});
docId = "test";
ask().then(() => console.log(JSON.stringify(answer.innerHTML)));
'''
    rendered = run_script(ui_script, code)
    assert "<mark>MEAL</mark> &amp; &lt;img&gt;" in rendered
    assert "Page 2" in rendered and "score 0.5" in rendered
    assert "&lt;local&gt;" in rendered
    assert "&lt;script&gt;bad()&lt;/script&gt;" in rendered
    assert "<script>" not in rendered
