from src.llm.openai_client import get_client

def test_openai_smoke():
    client = get_client()
    r = client.responses.create(
        model="gpt-4o-mini",
        input="Reply with: OK"
    )
    text = r.output_text.strip()
    assert "OK" in text