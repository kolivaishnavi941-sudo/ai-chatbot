import json
import os
from flask import Flask, Response, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

SYSTEM_PROMPT = {
    "role": "system",
    "content": "You are Vaishnavi's GPT, a helpful, concise, and friendly AI assistant.",
}


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages", [])

    if not messages:
        return {"error": "No messages provided."}, 400

    api_key = os.environ.get("GROQ_API_KEY")

    @stream_with_context
    def generate():
        if not api_key:
            yield f"data: {json.dumps({'error': 'GROQ_API_KEY environment variable is not set.'})}\n\n"
            yield "data: [DONE]\n\n"
            return

        try:
            client = Groq(api_key=api_key)
            stream = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[SYSTEM_PROMPT] + messages,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    yield f"data: {json.dumps({'token': token})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        yield "data: [DONE]\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)