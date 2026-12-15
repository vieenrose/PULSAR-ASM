# openai_server.py -- resident OpenAI-compatible server for the Jetson Nano
# Baho v2 engines (Gemma-3-270M Q8_0 via gemma3q, Qwen3.5-0.8B Q4_0 via
# fwd35q), Python 3.6 stdlib only (http.server).
#
# The engine binary is kept resident (E_SERVE=1) speaking the line protocol
#
#     R <max_new> <nstop> <stop_id...> <nprompt> <prompt_id...>\n
#     OK <gout> <prefill_ms> <decode_ms> <use_cache> <ntok_computed> <ids...>\n
#
# on stdin/stdout.  Prefix caching lives in the engine: it hashes/compares
# the longest common token prefix with the previous prompt and snapshots
# (KV cache / GDN+conv state) at that prefix, so repeated Baho requests pay
# only the short user-utterance delta + JSON decode after warm-up.
#
# Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions
# (non-streaming only; greedy decoding -- temperature etc. are accepted and
# ignored, as the engines are argmax-only).
#
# Example (on picard-desktop, Jetson Nano):
#   E_CTX=1024 python3 openai_server.py \
#       --engine-bin ./gemma3q --model models/gemma3_v2_q8_0.gguf \
#       --tokenizer tokenizers/gemma3/tokenizer.json \
#       --model-name baho-gemma3-270m-v2-q8_0 --port 18080
#   python3 openai_server.py --engine-bin ./fwd35q \
#       --model models/qwen35_v2_q4_0.gguf \
#       --tokenizer tokenizers/qwen35/tokenizer.json \
#       --model-name baho-qwen35-0.8b-v2-q4_0 --port 18081
from __future__ import print_function

import argparse
import json
import os
import subprocess
import sys
import threading
import time

try:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from socketserver import ThreadingMixIn
except ImportError:  # pragma: no cover (py2 fallback, unused)
    from BaseHTTPServer import BaseHTTPRequestHandler, HTTPServer  # noqa
    from SocketServer import ThreadingMixIn  # noqa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pure_tokenizer import PureTokenizer  # noqa: E402


def _now():
    return time.time()


class EngineError(RuntimeError):
    pass


class ResidentEngine(object):
    def __init__(self, binary, model_path, extra_env, kind):
        self.binary = binary
        self.model_path = model_path
        self.extra_env = extra_env or {}
        self.kind = kind
        self.proc = None
        self.lock = threading.Lock()
        self.started_at = None
        self.first_response_at = None
        self.stats = {
            'requests': 0,
            'cache_hits': 0,
            'prompt_tokens': 0,
            'cached_tokens': 0,
            'generated_tokens': 0,
            'prefill_ms_total': 0.0,
            'decode_ms_total': 0.0,
        }

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        env = dict(os.environ)
        env['E_SERVE'] = '1'
        env.update(self.extra_env)
        self.started_at = _now()
        self.proc = subprocess.Popen(
            [self.binary, self.model_path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=sys.stderr, env=env, bufsize=0)
        print('[server] engine started pid=%d bin=%s model=%s' %
              (self.proc.pid, self.binary, self.model_path), flush=True)

    def stop(self):
        p = self.proc
        self.proc = None
        if p is not None:
            try:
                if p.stdin:
                    p.stdin.close()
            except Exception:
                pass
            try:
                p.wait(timeout=5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def _generate_once(self, prompt_ids, max_new, stop_ids):
        stop = list(stop_ids)[:8]
        parts = ['R', str(int(max_new)), str(len(stop))]
        parts.extend(str(int(s)) for s in stop)
        parts.append(str(len(prompt_ids)))
        parts.extend(str(int(i)) for i in prompt_ids)
        line = (' '.join(parts) + '\n').encode('ascii')
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            raise EngineError('engine closed stdout (exit=%s)' % (self.proc.poll(),))
        text = resp.decode('ascii', 'replace').strip()
        fields = text.split()
        if not fields or fields[0] != 'OK':
            raise EngineError('bad engine response: %r' % (text[:200],))
        # OK gout prefill_ms decode_ms use_cache ntok_computed ids...
        gout = int(fields[1])
        prefill_ms = float(fields[2])
        decode_ms = float(fields[3])
        use_cache = int(fields[4]) != 0
        ntok_computed = int(fields[5])
        out_ids = [int(x) for x in fields[6:6 + gout]]
        return {
            'ids': out_ids,
            'prefill_ms': prefill_ms,
            'decode_ms': decode_ms,
            'use_cache': use_cache,
            'ntok_computed': ntok_computed,
        }

    def generate(self, prompt_ids, max_new, stop_ids):
        with self.lock:
            last_exc = None
            for attempt in range(2):
                try:
                    if not self.alive():
                        self.start()
                    result = self._generate_once(prompt_ids, max_new, stop_ids)
                    break
                except Exception as e:
                    last_exc = e
                    print('[server] engine request failed (attempt %d): %s' %
                          (attempt + 1, e), flush=True)
                    try:
                        self.stop()
                    except Exception:
                        pass
                    if attempt == 1:
                        raise EngineError(str(last_exc))
            if self.first_response_at is None:
                self.first_response_at = _now()
            st = self.stats
            st['requests'] += 1
            if result['use_cache']:
                st['cache_hits'] += 1
                st['cached_tokens'] += max(0, len(prompt_ids) - result['ntok_computed'])
            st['prompt_tokens'] += len(prompt_ids)
            st['generated_tokens'] += len(result['ids'])
            st['prefill_ms_total'] += result['prefill_ms']
            st['decode_ms_total'] += result['decode_ms']
            return result

    def health(self):
        now = _now()
        return {
            'status': 'ok' if self.alive() else 'engine_down',
            'engine_alive': self.alive(),
            'engine_pid': self.proc.pid if self.proc else None,
            'uptime_s': round(now - self.started_at, 3) if self.started_at else None,
            'first_response_s': (round(self.first_response_at - self.started_at, 3)
                                 if self.first_response_at and self.started_at else None),
            'stats': dict(self.stats),
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    server_version = 'PulsarServe/1.0'

    # -- plumbing ---------------------------------------------------------
    def log_message(self, fmt, *args):
        sys.stdout.write('[%s] %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'),
                                         fmt % args))
        sys.stdout.flush()

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        try:
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_json(self, code, message, err_type='invalid_request_error', param=None):
        self._send_json(code, {'error': {'message': message, 'type': err_type,
                                         'param': param, 'code': None}})

    def _read_json_body(self):
        length = int(self.headers.get('Content-Length') or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode('utf-8'))

    # -- routing ------------------------------------------------------------
    def do_GET(self):
        path = self.path.split('?', 1)[0]
        srv = self.server
        if path in ('/health', '/v1/health'):
            h = srv.engine.health()
            h['model'] = srv.model_name
            h['kind'] = srv.tokenizer.kind
            h['ctx'] = srv.ctx
            self._send_json(200, h)
        elif path in ('/v1/models', '/models'):
            self._send_json(200, {
                'object': 'list',
                'data': [{
                    'id': srv.model_name,
                    'object': 'model',
                    'created': int(srv.created_at),
                    'owned_by': 'pulsar-asm-jetson-nano',
                }],
            })
        elif path == '/' or path == '/v1':
            self._send_json(200, {
                'service': 'pulsar-asm-resident-serve',
                'model': srv.model_name,
                'kind': srv.tokenizer.kind,
                'endpoints': ['/health', '/v1/models', '/v1/chat/completions'],
            })
        else:
            self._send_error_json(404, 'not found: %s' % path, 'not_found_error')

    def do_POST(self):
        path = self.path.split('?', 1)[0]
        if path not in ('/v1/chat/completions', '/chat/completions'):
            self._send_error_json(404, 'not found: %s' % path, 'not_found_error')
            return
        srv = self.server
        t0 = _now()
        try:
            body = self._read_json_body()
        except Exception as e:
            self._send_error_json(400, 'invalid JSON body: %s' % e)
            return
        try:
            self._chat_completions(body, t0)
        except EngineError as e:
            self._send_error_json(502, 'engine error: %s' % e, 'server_error')
        except Exception as e:
            self._send_error_json(500, 'internal error: %s: %s' % (type(e).__name__, e),
                                  'server_error')

    def _chat_completions(self, body, t0):
        srv = self.server
        if body.get('stream'):
            self._send_error_json(400, 'streaming is not supported by this server')
            return
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, '"messages" must be a non-empty array')
            return
        for m in messages:
            if not isinstance(m, dict) or 'role' not in m or 'content' not in m:
                self._send_error_json(400, 'each message needs "role" and "content"')
                return

        max_new = body.get('max_tokens', body.get('max_completion_tokens'))
        if max_new is None:
            max_new = srv.default_max_tokens
        try:
            max_new = int(max_new)
        except Exception:
            self._send_error_json(400, '"max_tokens" must be an integer')
            return
        if max_new < 1:
            self._send_error_json(400, '"max_tokens" must be >= 1')
            return

        # client stop strings: single-token stops go to the engine; any
        # stop is also enforced textually after decoding (multi-token stop
        # strings are truncated from the content, finish_reason=stop).
        stop_strings = []
        raw_stop = body.get('stop')
        if isinstance(raw_stop, str):
            stop_strings = [raw_stop]
        elif isinstance(raw_stop, list):
            stop_strings = [s for s in raw_stop if isinstance(s, str)]

        tok = srv.tokenizer
        try:
            prompt_ids = tok.encode_chat(messages, add_generation_prompt=True,
                                         enable_thinking=False)
        except Exception as e:
            self._send_error_json(400, 'chat encoding failed: %s' % e)
            return
        if len(prompt_ids) >= srv.ctx:
            self._send_error_json(400, 'prompt_too_long: %d tokens >= ctx %d' %
                                  (len(prompt_ids), srv.ctx))
            return
        allowed = min(1024, srv.ctx - len(prompt_ids))
        max_new = min(max_new, allowed)

        stop_ids = list(srv.default_stop_ids)
        for s in stop_strings:
            enc = tok.encode(s, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in stop_ids:
                stop_ids.append(enc[0])

        result = srv.engine.generate(prompt_ids, max_new, stop_ids)
        out_ids = result['ids']

        stopped = any(i in srv.default_stop_ids or
                      (len(stop_ids) > len(srv.default_stop_ids) and i in stop_ids)
                      for i in out_ids)
        # truncate at the first stop token
        cut = len(out_ids)
        for idx, i in enumerate(out_ids):
            if i in stop_ids:
                cut = idx
                break
        content_ids = out_ids[:cut]
        content = tok.decode(content_ids, skip_special_tokens=True)
        text_stopped = False
        for s in stop_strings:
            if s and s in content:
                content = content.split(s, 1)[0]
                text_stopped = True
        if text_stopped:
            stopped = True
        finish_reason = 'stop' if (stopped or len(out_ids) < max_new) else 'length'

        cached = (len(prompt_ids) - result['ntok_computed']
                  if result['use_cache'] else 0)
        elapsed_ms = (_now() - t0) * 1000.0
        print('[server] chat prompt=%d cached=%d use_cache=%s gen=%d '
              'prefill=%.1fms decode=%.1fms total=%.1fms finish=%s' %
              (len(prompt_ids), cached, result['use_cache'], len(out_ids),
               result['prefill_ms'], result['decode_ms'], elapsed_ms,
               finish_reason), flush=True)

        self._send_json(200, {
            'id': 'chatcmpl-%d' % int(t0 * 1000),
            'object': 'chat.completion',
            'created': int(t0),
            'model': body.get('model') or srv.model_name,
            'choices': [{
                'index': 0,
                'message': {'role': 'assistant', 'content': content},
                'logprobs': None,
                'finish_reason': finish_reason,
            }],
            'usage': {
                'prompt_tokens': len(prompt_ids),
                'completion_tokens': len(out_ids),
                'total_tokens': len(prompt_ids) + len(out_ids),
                'prompt_tokens_details': {'cached_tokens': cached},
            },
            'prefix_cache': {
                'hit': bool(result['use_cache']),
                'cached_tokens': cached,
                'computed_tokens': result['ntok_computed'],
                'prefill_ms': result['prefill_ms'],
                'decode_ms': result['decode_ms'],
            },
        })

    do_PUT = do_POST
    do_DELETE = do_GET


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main(argv=None):
    ap = argparse.ArgumentParser(description='Resident OpenAI-compatible server for Pulsar Nano engines')
    ap.add_argument('--engine-bin', required=True)
    ap.add_argument('--model', required=True, help='GGUF path')
    ap.add_argument('--tokenizer', required=True, help='tokenizer.json path')
    ap.add_argument('--model-name', default=None)
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=18080)
    ap.add_argument('--ctx', type=int, default=None,
                    help='context size passed to the engine as E_CTX (default: engine default)')
    ap.add_argument('--default-max-tokens', type=int, default=256)
    ap.add_argument('--engine-env', action='append', default=[],
                    help='extra env K=V for the engine (repeatable)')
    args = ap.parse_args(argv)

    tokenizer = PureTokenizer(args.tokenizer)
    if tokenizer.kind == 'gemma':
        default_ctx = 1024
        default_stop_ids = [106, 1]        # <end_of_turn>, <eos>
    else:
        default_ctx = 4096
        default_stop_ids = [248046, 248044]  # <|im_end|>, <|endoftext|>
    ctx = args.ctx if args.ctx else default_ctx

    extra_env = {}
    if args.ctx:
        extra_env['E_CTX'] = str(args.ctx)
    for kv in args.engine_env:
        k, _, v = kv.partition('=')
        extra_env[k] = v

    engine = ResidentEngine(args.engine_bin, args.model, extra_env, tokenizer.kind)
    engine.start()

    server = Server((args.host, args.port), Handler)
    server.engine = engine
    server.tokenizer = tokenizer
    server.ctx = ctx
    server.default_stop_ids = default_stop_ids
    server.default_max_tokens = args.default_max_tokens
    server.model_name = args.model_name or os.path.splitext(
        os.path.basename(args.model))[0]
    server.created_at = _now()
    print('[server] listening on %s:%d model=%s kind=%s ctx=%d vocab=%d' %
          (args.host, args.port, server.model_name, tokenizer.kind, ctx,
           tokenizer.vocab_size), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        server.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
