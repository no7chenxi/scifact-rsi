"""DeepSeek Flash 适配器。所有实验共用同一 run_dir，单进程串行调用。

以微元记账，按高峰时段、输入全部未命中缓存估算费用上界。
只保存模型最终返回的 JSON 对象和用量，账本不含请求正文或凭据。
"""
import getpass
import hashlib
import http.client
import json
import os
import uuid
import warnings
from pathlib import Path


MODEL = "deepseek-flash"
LIMIT = 27_000_000  # 27 元，另留 3 元缓冲
INPUT, OUTPUT = 2, 8  # 微元/token，见 https://api-docs.deepseek.com/zh-cn/quick_start/pricing/


def normalize_key(text):
    # 兼容复制了 Authorization 前缀、引号或终端的粘贴标记。
    text = text.strip().removeprefix("\x1b[200~").removesuffix("\x1b[201~").strip()
    for prefix in ("authorization:", "bearer "):
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()
    if len(text) >= 2 and text[0]==text[-1] and text[0] in ("'",'"'):
        text = text[1:-1].strip()
    return text

def auth_status(token):
    """只查官方模型列表，不发送论断、不读取错误正文、不触发推理。"""
    conn = http.client.HTTPSConnection("api.deepseek.com", timeout=20)
    try:
        conn.request("GET","/models",headers={"Authorization":"Bearer "+token})
        return conn.getresponse().status
    except (OSError,http.client.HTTPException):
        raise RuntimeError("无法连接 DeepSeek 的模型列表，请检查网络后再试。") from None
    finally:
        conn.close()

def _post(body, token):
    """直连固定 HTTPS 主机。禁止跳转和自动重试。"""
    conn = http.client.HTTPSConnection("api.deepseek.com", timeout=120)
    try:
        conn.request("POST", "/chat/completions", body, {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        })
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"DeepSeek HTTP {reply.status}，保留预扣，未重试。")
        return json.loads(reply.read())
    except (OSError, http.client.HTTPException, ValueError):
        raise RuntimeError("DeepSeek 连接或响应异常，保留预扣，未重试。") from None
    finally:
        conn.close()


class Client:
    def __init__(self, run_dir: Path, check_key=False):
        self.check_key = check_key
        self.cache = Path(run_dir) / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.log = Path(run_dir) / "usage.jsonl"
        self._token = None
        self._pending = {}
        self._settled = self._input = self._output = 0
        if self.log.exists():
            try:
                with self.log.open(encoding="utf-8") as f:
                    for line in f:
                        self._apply(json.loads(line))
            except (ValueError, KeyError, TypeError, OSError):
                raise RuntimeError("用量账本损坏或无法读取，停止调用。") from None

    def _apply(self, row):
        if row["event"] == "reserve":
            self._pending[row["id"]] = row["micro_cny"]
        elif row["event"] == "settle":
            self._pending.pop(row["id"])
            self._settled += 1
            self._input += row["input_tokens"]
            self._output += row["output_tokens"]
        else:
            raise ValueError("未知账目")

    def _record(self, **row):
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._apply(row)

    def _remaining(self):
        return LIMIT - INPUT*self._input - OUTPUT*self._output - sum(self._pending.values())

    def summary(self) -> dict:
        """spent_cny 为已核销的保守估算，reserved_cny 为未核销预扣。"""
        return {
            "requests": self._settled + len(self._pending),
            "settled": self._settled, "pending": len(self._pending),
            "spent_cny": (INPUT*self._input + OUTPUT*self._output) / 1_000_000,
            "reserved_cny": sum(self._pending.values()) / 1_000_000,
            "remaining_cny": self._remaining() / 1_000_000,
            "input_tokens": self._input, "output_tokens": self._output,
        }

    def status(self, message):
        # 仅接收程序固定提示，不记录服务端返回内容、请求头或用户输入。
        (self.log.parent/"flash_status.txt").write_text(message+"\n",encoding="utf-8")
        print(message,flush=True)

    def _credential(self):
        if self._token:
            return self._token
        token = normalize_key(os.getenv("DEEPSEEK_API_KEY", ""))
        while True:
            if not token:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", getpass.GetPassWarning)
                    try:
                        token = normalize_key(getpass.getpass("DeepSeek API Key（隐藏输入，直接回车取消）: "))
                    except (OSError, EOFError, getpass.GetPassWarning):
                        raise RuntimeError("请在本地终端设置 DEEPSEEK_API_KEY。") from None
            if not token:
                raise RuntimeError("已取消。")
            if not all(33 <= ord(x) <= 126 for x in token) or (self.check_key and (
                    not token.startswith("sk-") or "*" in token or "..." in token or len(token)<12)):
                if not self.check_key:
                    raise RuntimeError("DeepSeek API Key 格式异常。")
                self.status("格式异常，请粘贴完整的 sk- 开头的官方 API Key，不能使用打码的值。")
                token = ""
                continue
            if self.check_key:
                self.status("正在检查 DeepSeek 密钥，尚未发起本次推理。")
                try:
                    code=auth_status(token)
                except RuntimeError:
                    self.status("无法连接 DeepSeek，认证检查未完成。")
                    raise
                if code==401:
                    self.status("认证失败 HTTP 401。请在 https://platform.deepseek.com/api_keys 新建并复制完整密钥后重输。")
                    token=""
                    continue
                if code!=200:
                    self.status(f"认证检查返回 HTTP {code}，未发起本次推理。")
                    raise RuntimeError("请检查官方 API 服务状态。")
                self.status("认证通过，开始运行。按 Ctrl+C 可中断，重新运行会复用已完成的回答。")
            self._token=token
            return token

    def ask(self, system: str, prompt: str, key: str, max_tokens: int = 300) -> dict:
        """key 是实验任务编号。相同编号且请求内容完全相同才会复用答案。"""
        try:
            return self._ask(system, prompt, key, max_tokens)
        except (ValueError, OSError, TypeError, KeyError, IndexError, AttributeError):
            raise RuntimeError("请求、响应或本地文件异常，已停止，请核对用量账本。") from None

    def _ask(self, system, prompt, key, max_tokens):
        if type(max_tokens) is not int or not 1 <= max_tokens <= 393216:
            raise RuntimeError("max_tokens 超出范围。")
        body = json.dumps({
            "model": MODEL, "temperature": 0, "max_tokens": max_tokens,
            "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system + "\nReturn only one JSON object."},
                         {"role": "user", "content": prompt}],
        }, ensure_ascii=False, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(key.encode() + b"\0" + body).hexdigest()
        path = self.cache / (digest + ".json")
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(cached, dict):
                raise RuntimeError("缓存格式异常，停止调用。")
            return cached

        # 发送前以整个请求的 UTF-8 字节数外加 512 token 格式开销保守预扣。
        reserve = INPUT*(len(body) + 512) + OUTPUT*max_tokens
        if reserve > self._remaining():
            raise RuntimeError("本次预扣将突破 27 元预算，未发出请求。")
        token = self._credential()
        req = uuid.uuid4().hex
        self._record(event="reserve", id=req, digest=digest, micro_cny=reserve)
        try:
            result = _post(body, token)
        except RuntimeError as err:
            if self.check_key:
                self.status(str(err))
            raise
        usage = result["usage"]
        n, m = usage["prompt_tokens"], usage["completion_tokens"]
        if any(type(x) is not int or x < 0 for x in (n, m)):
            raise RuntimeError("DeepSeek 未返回有效用量，保留预扣。")
        self._record(event="settle", id=req, input_tokens=n, output_tokens=m,
                     micro_cny=INPUT*n + OUTPUT*m)
        choice = result["choices"][0]
        if choice["finish_reason"] != "stop":
            raise RuntimeError("模型输出未正常结束，已记账，未重试。")
        obj = json.loads(choice["message"]["content"])
        if not isinstance(obj, dict):
            raise RuntimeError("模型未返回 JSON 对象，已记账，未重试。")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        tmp.replace(path)
        return obj
