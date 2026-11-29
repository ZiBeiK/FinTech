import hashlib, json, os, time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
CFG = json.loads(Path('config.json').read_text(encoding='utf-8'))
if not os.environ.get('DEEPSEEK_API_KEY'):
    raise RuntimeError('缺少 DEEPSEEK_API_KEY。请将 .env.example 复制为 .env 并填入自己的密钥。')
client = OpenAI(api_key=os.environ['DEEPSEEK_API_KEY'],
                base_url=CFG['base_url'], timeout=CFG['timeout_seconds'],
                max_retries=2)

def call_llm(system: str, user: str, *, json_mode=True) -> dict:
    request = dict(model=CFG['model'],
                   messages=[{'role':'system','content':system},
                             {'role':'user','content':user}],
                   temperature=CFG['temperature'], max_tokens=CFG['max_tokens'],
                   stream=False, extra_body={'thinking': {'type':'disabled'}})
    if json_mode:
        request['response_format'] = {'type':'json_object'}
    key = hashlib.sha256(json.dumps([CFG['base_url'], CFG['prompt_version'], request],
                         sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    path = Path('cache') / (key + '.json')
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return {**json.loads(path.read_text(encoding='utf-8')), 'cache_hit': True}
    start = time.perf_counter()
    res = client.chat.completions.create(**request)
    text = res.choices[0].message.content or ''
    if res.choices[0].finish_reason != 'stop' or not text.strip():
        raise ValueError('Empty or truncated model output')
    obj = json.loads(text) if json_mode else text
    if json_mode and not isinstance(obj, dict):
        raise ValueError('Expected JSON object')
    usage = res.usage
    out = {'data': obj, 'raw': text, 'request_id': res.id,
           'model': res.model, 'timestamp': time.time(),
           'input_tokens': usage.prompt_tokens if usage else None,
           'output_tokens': usage.completion_tokens if usage else None,
           'latency_s': time.perf_counter()-start, 'cache_hit': False,
           'call_key': key}
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)
    return out
