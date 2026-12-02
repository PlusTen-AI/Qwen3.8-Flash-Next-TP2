"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): Qwen's own chat — 0.1.7's
server/chat.py kept whole as server/qwen_chat.py — given to the frame as its Chat, Parser and request normalisation
(chat.py: chat_model.Chat replaces the Jinja Chat), so the template, the tokens, plain_specials and the parser are
0.1.7's exactly:

- render: the checkpoint's chat_template.jinja as transformers renders it (qwen_chat.Chat.render: reasoning_effort and
  enable_thinking as vLLM passes them, the client's chat_template_kwargs winning), the messages as vLLM 0.32 hands
  them to this template (content parts, tool-call arguments as objects), images / videos as the template's
  {"type": "image" | "video"} items.
- plain_specials (server.plain_specials, on by default): every marker text a client wrote (in any message, reasoning,
  tool-call arguments, tool definitions) is quoted before rendering and encoded as ordinary text (encode_shielded).
- tool_choice forcing: required → "<tool_call>"; named → "<tool_call>\\n<function=NAME>\\n" (as 0.1.7's app).
- Parser: vLLM's qwen3 reasoning parser and qwen3_xml tool parser (qwen_chat.Parser) on the detokenised text, the
  streamed tool-call deltas as vLLM 0.32 streams them (stream=), a call cut off by max_tokens kept as text (the finish
  reason the frame passes as final).
The frame's thinking decision (chat.thinking_mode with EFFORT_LEVEL / EFFORT_DEFAULT below) and its incremental
detokeniser for /v1/completions (proto/stream.py) are used as they are.

Efforts (the template's reasoning_effort levels low / medium / xhigh): none / no_think / enable_thinking false →
thinking off (the template's own switch); minimal, low → low; medium → medium; high, xhigh, max, none named → xhigh;
anything else → 400. Each level has its [thinking] budget_<level> (0 = none).

Images / videos (server/media.py, vision.enabled): the parts' (kind, url) in order; encode_chat expands each
placeholder (vision.expand) and hands the scheduler the prompt's media plan (media.Plan: mRoPE positions, media rows,
the items' embeddings or their tower jobs)."""
import dataclasses

import qwen_chat as Q

# ---- the frame's names (chat.py, proto/render.py; its Jinja path is not used here) ------------------------------------
THINK = "<think>"
THINK_END = "</think>"
CALLS = CALLS_END = ""  # (no block marker around the calls)
CALL = "<tool_call>"
CALL_END = "</tool_call>"  # the one-call stop token
GRAMMAR = ()
KNOWN_ROLES = ("system", "user", "assistant", "tool")
KWARGS = ("add_vision_id", "preserve_thinking")  # the template's own options (qwen_chat passes every kwarg through)
MSG_STARTS = ("<|im_start|>",)  # opens every message (P146: a checkpoint at the start of a prompt's last message)
OFF_CLOSES_THINK = False  # the template has its off switch (enable_thinking false)

# a named effort → the [thinking] budget_<level> level and the template's reasoning_effort; none named → xhigh
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}
EFFORT_DEFAULT = "xhigh"

TemplateError = Q.TemplateError
normalize_tools = Q.normalize_tools


def prepare_message(m):
    return m


def template_vars(thinking, level):
    return {"enable_thinking": bool(thinking), "reasoning_effort": level or "none"}


def tool_kwargs(body, kw):
    return kw


def _vision_on():
    """The vision tower runs here (vision.enabled: server/media.py start() on rank 0)."""
    try:
        import media
    except ModuleNotFoundError:
        return False
    return media.CFG is not None


class Messages(list):
    """normalize_messages' result: the messages as checked (0.1.7's normalisation without quoting — Chat.render quotes
    while it renders them again from .raw) and their (kind, url) media in order (.media)."""
    raw, media = None, ()


def normalize_messages(messages):
    """qwen_chat.normalize_messages (vLLM 0.32's message shapes; image_url / video_url parts → (kind, url) when vision is
    on, else a 400)."""
    items = [] if _vision_on() else None
    out = Messages(Q.normalize_messages(messages, None, items))
    out.raw, out.media = messages, tuple(items or ())
    return out


@dataclasses.dataclass(frozen=True)
class Rendered:
    """The rendered prompt text, whether the reply starts inside <think> (the request's thinking decision: the frame's
    parser and scheduler state, as 0.1.7's app passed it) and the (kind, url) media in order."""
    text: str
    reasoning: bool
    media: tuple = ()


class Chat:
    def __init__(self, model_dir, plain_specials=True):
        self.q = Q.Chat(model_dir)
        self.model_dir, self.plain = model_dir, bool(plain_specials)
        self.tok = self.q.tok
        sp = self.q._sp_id
        self.think, self.think_end = sp[THINK], self.q.think_end
        self.call, self.call_end = sp[CALL], sp[CALL_END]
        self.calls = self.calls_end = None
        self.msg_start = {self.q.im_start}
        self.eos, self.defaults = self.q.eos, self.q.defaults

    def template_kwargs(self, body):
        """The client's chat_template_kwargs (all passed to the template, as vLLM)."""
        return dict(body.get("chat_template_kwargs") or {})

    def render(self, messages, tools=None, thinking=True, level=EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """0.1.7's chat_prompt / tokenize_ids up to the text: the messages normalised again with plain_specials' quoting,
        the template's kwargs = the client's with enable_thinking = the decision (and reasoning_effort = its level)."""
        quote = self.q.quote if self.plain else None
        items = [] if _vision_on() else None
        msgs = Q.normalize_messages(getattr(messages, "raw", None) or messages, quote, items)
        kw = dict(kwargs or {}, enable_thinking=thinking)
        if thinking:
            kw["reasoning_effort"] = level  # the decided level, whatever form it came in
        text = self.q.render(msgs, tools=Q.quote_tools(tools, quote) or tools, reasoning_effort=level or "none",
                             kwargs=kw, add_generation_prompt=add_generation_prompt)
        return Rendered(text, bool(thinking), tuple(items or ()))

    def encode_chat(self, rendered):
        """The prompt's ids (plain_specials: quoted markers as text); with images / videos each placeholder expanded and
        the media plan attached (server/media.py: fetched, decoded, preprocessed here — a media worker thread — and
        queued for the vision tower)."""
        ids = (self.q.encode_shielded if self.plain else self.q.encode)(rendered.text)
        if not rendered.media:
            return ids
        import media
        return media.prompt(ids, media.items(list(rendered.media)), self.q.tok)

    def force_ids(self, named=None):
        """tool_choice forcing (0.1.7): required — the <tool_call> token only (forcing "\\n<function=" too splits the text
        where the model would not, and the names it then writes drift); named — the call's opening with the name."""
        return self.q.encode(f"<tool_call>\n<function={named}>\n" if named else "<tool_call>")

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): the tokenizer with its added tokens, as vLLM."""
        return self.q.encode(text)

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


class Parser:
    """qwen_chat.Parser behind the frame's call (token ids in, events out): 0.1.7's detokeniser and parser, the tool
    schemas' properties for typing the arguments, stream = whether the reply streams (tool-call deltas), final = the
    finish reason ("length": a call cut off stays text). max_calls: the frame's one-call rule — here the stop at
    </tool_call> already ends the reply after the first call (0.1.7)."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None, stream=False):
        schemas = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {}
                   for t in tools or []}
        self.det = Q.Detok(chat.q)
        self.p = Q.Parser(thinking, bool(tools), suppress, schemas, stream=bool(stream))

    def feed(self, ids, final=False):
        txt = self.det.add(list(ids)) if ids else ""
        if final:
            txt += self.det.flush()
        return self.p.feed(txt, final=final)
