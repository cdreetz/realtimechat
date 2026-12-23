"""Validate the tool-capable streaming frontend using synthetic input only."""
import json
import os
import time
from pathlib import Path

import requests
from probe import BASE, MODEL, fixture, user

NATIVE = os.environ.get("RT_QWEN_ENGINE") == "qwen4-h200-v3"
if NATIVE:
    MODEL += "-FP8"
    HEADERS = {}
else:
    BASE = "http://127.0.0.1:8001"
    HEADERS = {"Authorization": "Bearer " + (Path.home()/".rt-qwen-key").read_text().strip()}
SESSION = requests.Session()
SESSION.trust_env = False
TOOL = dict(type="function", function=dict(name="read_meter", description="Read the meter code.",
                                           parameters=dict(type="object", properties={})))

def chat(messages, effort='low', choice='auto', limit=512):
    start = time.monotonic()
    if NATIVE and effort == "none":
        effort = "off"
    with SESSION.post(BASE + "/v1/chat/completions", timeout=30, allow_redirects=False,
                       json=dict(messages=messages, tools=[TOOL], tool_choice=choice, model=MODEL,
                                 stream=True, max_completion_tokens=limit, reasoning_effort=effort),
                       headers=HEADERS, stream=True) as response:
        response.raise_for_status()
        answer, calls, first = '', [], None
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                break
            obj = json.loads(raw)
            assert "error" not in obj, obj
            assert obj["model"] == MODEL
            delta = obj["choices"][0]["delta"]
            if first is None and (delta.get("content") or delta.get("tool_calls") or delta.get("reasoning_content")):
                first = round((time.monotonic()-start)*1000,1)
            calls.extend(delta.get("tool_calls",[]))
            answer += delta.get("content","")
        else:
            raise ValueError('No [DONE]')
        print('first_ms', first, 'full_ms', round((time.monotonic()-start)*1000,1),
              'tokens', obj['usage']['completion_tokens'], 'tps', round(obj['timings']['decode_tps'],1),
              'finish',obj['choices'][0]['finish_reason'], 'calls', len(calls), 'reply', answer[:90])
        assert obj['choices'][0]['finish_reason'] in ('tool_calls','stop')
        return answer, calls

def image(code):
    return {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+fixture(code)}}

if __name__ == '__main__':
    if NATIVE:
        assert SESSION.get(BASE+"/health", timeout=6).json()["status"] == "ok"
        assert MODEL in [m["id"] for m in SESSION.get(BASE+"/v1/models",timeout=6).json()["data"]]
        print("Native v3 model and health confirmed")
    msgs=[user("Call read_meter to get the code, then tell me only that code.")]
    _, calls=chat(msgs)
    assert len(calls)==1 and calls[0]['function']['name']=='read_meter'
    msgs.extend([dict(role='assistant',content=None,tool_calls=calls),
                 dict(role='tool',tool_call_id=calls[0]['id'],content='The meter code is 67431.')])
    assert '67431' in chat(msgs)[0]
    assert '67431' in chat(msgs,choice='none')[0]
    for effort in ['none','low']:
        answer, calls = chat([user([image("RIVER"), image("LIME"),
                                  dict(type='text',text="What two words are shown? Respond with just the two words in image order.")])],effort)
        assert 'RIVER' in answer.upper() and 'LIME' in answer.upper() and not calls
    answer, calls = chat([user("Write a 180 word fairy tale about a seal named Luna.")], 'none',limit=1024)
    assert not calls and len(answer)>200
