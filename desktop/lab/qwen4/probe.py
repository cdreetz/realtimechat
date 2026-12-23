"""Test the supplied engine directly on loopback. Generated pixels, no input events."""
import base64
import io
import json
import time

import requests
from PIL import Image, ImageDraw, ImageFont
from websockets.sync.client import connect

BASE = 'http://127.0.0.1:8080'
MODEL = 'Qwen/Qwen4-35B-A3B'
CHAT = '/v1/chat/completions'


def get(path):
    res = requests.get(BASE + path, timeout=8)
    res.raise_for_status()
    return res.json()


def call(messages, stream=False, **fields):
    payload = dict(model=MODEL, max_tokens=96, messages=messages, stream=stream, **fields)
    start = time.monotonic()
    with requests.post(BASE + CHAT, json=payload, stream=stream, timeout=15) as res:
        res.raise_for_status()
        if not stream:
            obj = res.json()
            print("HTTP", obj["timings"])
            return obj["choices"][0]["message"]
        parts = []
        for line in res.iter_lines(chunk_size=1):
            if not line.startswith(b'data:'):
                continue
            raw = line.split(b':', 1)[1].strip()
            if raw == b'[DONE]':
                break
            part = json.loads(raw)
            text = part["choices"][0]["delta"].get("content")
            if text:
                if not parts:
                    print("SSE first delta ms", round(1000 * (time.monotonic()-start), 1))
                parts.append(text)
        else:
            raise ValueError("No [DONE]")
        assert parts and part['choices'][0]['finish_reason'] == 'stop'
        print('SSE', len(parts), 'deltas', part['timings'])
        return ''.join(parts)


def fixture(code):
    img = Image.new('RGB', (1280, 720), 'white')
    ImageDraw.Draw(img).text((640,360), code, fill='black', anchor='mm',
                             font=ImageFont.truetype("DejaVuSans-Bold.ttf", 140))
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def user(text):
    return dict(role='user', content=text)


def main():
    state = get('/health')
    print(state, get('/v1/models'))
    assert state['status'] == 'ok'
    resp = call([user("How much is 17 plus 24? Respond with the integer only.")])
    assert "41" in resp['content']
    question = "Transcribe the large word in the picture. Answer with that word only."
    pic = fixture("ORBIT")
    result = call([user([dict(type="image_url", image_url={"url":"data:image/jpeg;base64,"+pic}),
                         dict(type="text", text=question)])], stream=True)
    assert 'ORBIT' in result.upper()
    with connect(BASE.replace('http:', 'ws:') + '/ws', open_timeout=5) as ws:
        ws.send(json.dumps(dict(type='set_system', system="Read the provided picture.")))
        print("ws setup", ws.recv(timeout=8))
        for i, word in enumerate(["RIVER", "LIME"]):
            ws.send(json.dumps(dict(type="act", id=str(i), text=question, image_base64=fixture(word),
                                    stream=True, max_tokens=40)))
            chunks = []
            while True:
                data = json.loads(ws.recv(timeout=10))
                if data['type'] == 'done':
                    break
                assert data['type'] == 'delta', data
                chunks.append(data['text'])
            print("ws", word, data)
            assert word in ''.join(chunks).upper() and data['id'] == str(i)
    # Distinguish an actual function call from a model describing a call in prose.
    tool = dict(type="function", function=dict(name="read_meter", description="Read the meter.",
                                                parameters=dict(type="object", properties={})))
    result = call([user("Call read_meter now.")], tools=[tool], tool_choice='required')
    print('native function call?', bool(result.get('tool_calls')))
    data = [user("What is the meter code? Respond with the code only."),
            dict(role="assistant", content="", tool_calls=[dict(id="t",type="function",function=dict(name="read_meter",arguments="{}"))]),
            dict(role="tool", tool_call_id="t", content="The meter code is 67431.")]
    result = call(data)
    print('tool history?', '67431' in result['content'])


if __name__ == "__main__":
    main()
