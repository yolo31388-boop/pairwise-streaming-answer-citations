"""流式回答渲染与引用锚点引擎（streamcite）。

六条机制与入口的对应关系：

  渲染按增量缓冲 -> stc_incremental_buffer  半截代码块/被拆开的围栏标记不渲染
  角标按语义节点 -> stc_anchor_semantic     引用挂在段落/标题/列表项上，而非字符下标
  跳转按模糊锚点 -> stc_fuzzy_anchor        源文档更新后按归一化+相似度定位，找不到不抛异常
  跟随按用户意图 -> stc_follow_intent       手动上滑即锁定，程序化滚动不抢意图，回底再恢复
  图片按占位预留 -> stc_image_reserve       按宽高比预留盒模型，离线只换骨架不塌排版
  提交按稳定帧   -> stc_stable_frame        抖动帧去抖+去重，只提交内容稳定的帧

其余九个入口负责装载、构建、渲染、校验、指标、审计、降级、确定性与回放。
全部实现仅依赖标准库；任何公开入口收到非预期输入（如整数 1）都返回空结构而非抛异常。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from typing import Any, Iterable

__all__ = [
    "stc_incremental_buffer",
    "stc_anchor_semantic",
    "stc_fuzzy_anchor",
    "stc_follow_intent",
    "stc_image_reserve",
    "stc_stable_frame",
    "load_streamcite",
    "build_streamcite",
    "render_streamcite",
    "validate_streamcite",
    "metrics_streamcite",
    "audit_streamcite",
    "fallback_streamcite",
    "determinism_streamcite",
    "replay_streamcite",
]


# --------------------------------------------------------------------------- #
# 数据模型
# --------------------------------------------------------------------------- #


@dataclass
class Citation:
    """一条引用。键是语义节点 node_id，而不是绝对字符位置。"""

    id: str
    node_id: str | None = None
    source: str | None = None
    anchor_text: str = ""
    pos: int | None = None  # 仅在输入带字符位置时临时保留，输出语义化后不再依赖
    status: str = "unresolved"  # exact / fuzzy / text-only / unresolved

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SemanticNode:
    """语义节点：标题、段落、列表项、引用块、代码块。"""

    id: str
    type: str  # heading / paragraph / list_item / quote / code
    text: str
    level: int = 0
    slug: str = ""
    span: tuple[int, int] = (0, 0)
    citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["span"] = list(self.span)
        return d


@dataclass
class ImagePlaceholder:
    id: str
    alt: str
    url: str
    aspect_ratio: float
    width: int | None = None
    height: int | None = None
    offline: bool = False
    reserved: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StreamCiteDocument:
    chunks: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""
    nodes: list[SemanticNode] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    images: list[ImagePlaceholder] = field(default_factory=list)
    frames: list[dict[str, Any]] = field(default_factory=list)
    source_docs: dict[str, str] = field(default_factory=dict)
    buffer_events: list[dict[str, Any]] = field(default_factory=list)
    scroll_events: list[dict[str, Any]] = field(default_factory=list)
    anchor_matches: list[dict[str, Any]] = field(default_factory=list)
    held: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks": self.chunks,
            "text": self.text,
            "nodes": [n.to_dict() for n in self.nodes],
            "citations": [c.to_dict() for c in self.citations],
            "images": [i.to_dict() for i in self.images],
            "frames": self.frames,
            "source_docs": dict(self.source_docs),
            "buffer_events": self.buffer_events,
            "scroll_events": self.scroll_events,
            "anchor_matches": self.anchor_matches,
            "held": self.held,
            "meta": dict(self.meta),
        }


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*\S)\s*$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_FENCE_RE = re.compile(r"^(\s{0,3})(`{3,}|~{3,})(.*)$")
_MARKER_RE = re.compile(r"【(\d+)】|\[\^?(\d+)\]")
_IMG_MD_RE = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\((?P<url>[^)\s]+)(?:\s+\"(?P<title>[^\"]*)\")?\)"
)
_IMG_HTML_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_ATTR_RE = re.compile(r"""([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*=\s*["']([^"']*)["']""")
_WH_RE = re.compile(r"(?:^|[^0-9])(\d{2,5})\s*[x×]\s*(\d{2,5})")


def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _normalize_text(value: Any) -> str:
    """归一化：小写、去 Markdown 符号、压缩并移除空白，中英文都适用。"""
    s = str(value if value is not None else "").lower()
    s = re.sub(r"[`*_~#>\[\]()!]", " ", s)
    s = re.sub(r"\s+", "", s, flags=re.UNICODE)
    return s


def _normalize_index_map(text: str) -> tuple[str, list[int]]:
    """归一化文本，同时返回每个归一化字符对应的原文下标。

    解决“归一化删掉空白后，归一化位置无法直接映射回原文行号”的问题。
    """
    lowered = str(text or "").lower()
    cleaned = re.sub(r"[`*_~#>\[\]()!]", " ", lowered)
    out_chars: list[str] = []
    index_map: list[int] = []
    for i, ch in enumerate(cleaned):
        if ch.isspace():
            continue
        out_chars.append(ch)
        index_map.append(i)
    return "".join(out_chars), index_map


def _slugify(text: str) -> str:
    s = re.sub(r"[^\w一-鿿-]+", "-", str(text).lower(), flags=re.UNICODE)
    return s.strip("-")[:48] or "section"


def _as_chunks(value: Any) -> list[dict[str, Any]]:
    """把 str / list[str] / list[dict] / 数字 统一成 [{seq, text, ts?}]。"""
    if value is None or isinstance(value, (int, float, bool)):
        return []
    if isinstance(value, str):
        return [{"seq": 0, "text": value}] if value else []
    if isinstance(value, dict):
        if "chunks" in value and isinstance(value["chunks"], list):
            return _as_chunks(value["chunks"])
        if "text" in value and isinstance(value["text"], str):
            return [{"seq": 0, "text": value["text"]}]
        return []
    if isinstance(value, Iterable):
        out: list[dict[str, Any]] = []
        for i, item in enumerate(value):
            if isinstance(item, dict):
                out.append(
                    {
                        "seq": item.get("seq", i),
                        "text": str(item.get("text", item.get("content", ""))),
                        "ts": item.get("ts"),
                    }
                )
            else:
                out.append({"seq": i, "text": str(item)})
        return out
    return []


def _line_type(line: str) -> str:
    if not line.strip():
        return "blank"
    if _FENCE_RE.match(line):
        return "fence"
    if _HEADING_RE.match(line):
        return "heading"
    if _LIST_RE.match(line):
        return "list_item"
    if _QUOTE_RE.match(line):
        return "quote"
    return "paragraph"


# --------------------------------------------------------------------------- #
# 1. 渲染按增量缓冲
# --------------------------------------------------------------------------- #


class IncrementalBuffer:
    """增量 Markdown 缓冲器（块状态机）。

    不变量：
      - 未闭合的围栏代码块整体留在 held/cur 中，绝不吐出半截代码块；
      - 围栏标记被拆到两个增量（如 `` `` 与 ``` ` ``）时，在拼完整行前不判定；
      - 末尾不完整行、以及尚未见到终止边界（空行/围栏闭合/自终止块）的普通
        段落，在流进行中始终保留，只在 finish() 结算，下游只收到完整块；
      - 已 flush 的内容只增不改，下游可以安全做增量 DOM 追加。
    """

    def __init__(self, mode: str = "balanced") -> None:
        if mode not in ("balanced", "line", "block"):
            raise ValueError(f"unknown buffer mode: {mode}")
        self.mode = mode
        self._held_line = ""
        self._blocks: list[dict[str, Any]] = []  # 已切分、待 flush 的块
        self._cur: list[str] = []                # 正在累积的当前块
        self._cur_is_fence = False
        self._in_fence = False
        self._fence_char = ""
        self._fence_len = 0
        self._seq = 0
        self.total_in = 0
        self.total_held = 0

    @property
    def in_fence(self) -> bool:
        return self._in_fence

    @property
    def held(self) -> str:
        """尚未拼成完整行的残字（块级缓冲见 total_held）。"""
        return self._held_line

    def push(self, text: str) -> list[dict[str, Any]]:
        text = str(text or "")
        self.total_in += len(text)
        self._held_line += text
        events: list[dict[str, Any]] = []
        while "\n" in self._held_line:
            line, self._held_line = self._held_line.split("\n", 1)
            self._absorb(line)
            events.extend(self._flush_ready())
        self._refresh_held()
        return events

    def finish(self) -> list[dict[str, Any]]:
        """流结束：残余 held 结算为最后一行，未闭合围栏安全补闭，不丢字。"""
        events: list[dict[str, Any]] = []
        if self._held_line:
            self._absorb(self._held_line)
            self._held_line = ""
        if self._in_fence and self._cur:
            self._cur.append(self._fence_char * max(self._fence_len, 3))
            self._in_fence = False
            self._cur_is_fence = False
        if self._cur:
            self._blocks.append(
                self._mk_block(list(self._cur), self._cur_is_fence, term=True, blank=False)
            )
            self._cur = []
        for blk in self._blocks:
            blk["term"] = True  # 流结束，block 模式的空行要求也解除
        saved = self.mode
        self.mode = "balanced"
        events.extend(self._flush_ready())
        self.mode = saved
        self.total_held = 0
        return events

    def _absorb(self, line: str) -> None:
        fence = _FENCE_RE.match(line)
        if not self._in_fence:
            if fence:
                # 开围栏：引导句（如“这是代码：”）先独立成块
                if self._cur and not self._cur_is_fence:
                    self._blocks.append(
                        self._mk_block(list(self._cur), False, term=True, blank=False)
                    )
                    self._cur = []
                _, marker, _ = fence.groups()
                self._in_fence = True
                self._fence_char = marker[0]
                self._fence_len = len(marker)
                self._cur_is_fence = True
                self._cur = [line]
            elif not line.strip():
                if self._cur:
                    self._blocks.append(
                        self._mk_block(list(self._cur), self._cur_is_fence, term=True, blank=True)
                    )
                    self._cur = []
            else:
                lt = _line_type(line)
                if lt in ("heading", "list_item", "quote"):
                    # 自终止块：先结算前一个普通段，再独立成块
                    if self._cur:
                        self._blocks.append(
                            self._mk_block(list(self._cur), False, term=True, blank=False)
                        )
                        self._cur = []
                    self._cur = [line]
                    self._blocks.append(
                        self._mk_block(list(self._cur), False, term=True, blank=False)
                    )
                    self._cur = []
                else:
                    self._cur.append(line)
        else:
            self._cur.append(line)
            if fence and fence.group(2)[0] == self._fence_char \
                    and len(fence.group(2)) >= self._fence_len:
                self._in_fence = False
                self._blocks.append(
                    self._mk_block(list(self._cur), True, term=True, blank=False)
                )
                self._cur = []
                self._cur_is_fence = False

    def _mk_block(self, blines: list[str], is_fence: bool, term: bool, blank: bool) -> dict[str, Any]:
        return {
            "lines": blines,
            "btype": "code" if is_fence else _line_type(blines[0]),
            "term": term,
            "blank": blank,
        }

    def _flush_ready(self) -> list[dict[str, Any]]:
        if self._in_fence:
            return []  # 围栏未闭合，整体按住
        ready: list[dict[str, Any]] = []
        keep: list[dict[str, Any]] = []
        for blk in self._blocks:
            is_ready = blk["term"]
            if self.mode == "block" and blk["btype"] == "paragraph" and not blk["blank"]:
                is_ready = False
            (ready if is_ready else keep).append(blk)
        self._blocks = keep
        events = [self._emit(b["lines"], b["btype"]) for b in ready]
        self._refresh_held()
        return events

    def _emit(self, blines: list[str], btype: str | None = None) -> dict[str, Any]:
        text = "\n".join(blines)
        self._seq += 1
        if btype is None:
            btype = "code" if _FENCE_RE.match(blines[0]) else _line_type(blines[0])
        return {
            "seq": self._seq,
            "text": text,
            "block_type": btype,
            "line_count": len(blines),
            "held": self._held_line,
            "in_fence": self._in_fence,
        }

    def _refresh_held(self) -> None:
        pending_chars = sum(
            len(ln) + 1 for blk in self._blocks for ln in blk["lines"]
        ) + sum(len(ln) + 1 for ln in self._cur)
        self.total_held = len(self._held_line) + pending_chars



def stc_incremental_buffer(chunks: Any, *, mode: str = "balanced") -> dict[str, Any]:
    """按增量缓冲 Markdown，返回逐次 flush 事件与最终 held 状态。"""
    norm = _as_chunks(chunks)
    buf = IncrementalBuffer(mode=mode)
    events: list[dict[str, Any]] = []
    for ch in norm:
        events.extend(buf.push(ch["text"]))
    tail = buf.finish()
    events.extend(tail)
    flushed = "".join(
        ev["text"] + ("\n" if not ev["text"].endswith("\n") else "") for ev in events
    )
    partial_leaks = [
        ev["seq"]
        for ev in events
        if ev["in_fence"] and ev["block_type"] != "code"
    ]
    return {
        "events": events,
        "flushed": flushed.rstrip("\n"),
        "held": buf.held,
        "in_fence": buf.in_fence,
        "chunk_count": len(norm),
        "event_count": len(events),
        "total_in": buf.total_in,
        "partial_code_leak": bool(partial_leaks),
    }


# --------------------------------------------------------------------------- #
# 2. 角标按语义节点
# --------------------------------------------------------------------------- #

# 行内引用角标：[1]、[^1]、【1】
_CITE_MARK_RE = re.compile(r"【(\d+)】|\[\^?(\d+)\]")


def _parse_semantic_nodes(markdown_text: str) -> list[SemanticNode]:
    """把 Markdown 切成语义节点。

    span 用“行起始偏移表”计算，不做任何手动字符累加，保证在文本前面插入
    任意内容后，所有节点位置整体正确平移、不会错位。
    """
    text = str(markdown_text or "")
    lines = text.split("\n")
    # 每行在原文中的起始字符下标
    line_offsets: list[int] = []
    offset = 0
    for ln in lines:
        line_offsets.append(offset)
        offset += len(ln) + 1  # +1 对应被 split 吃掉的换行符

    nodes: list[SemanticNode] = []
    idx = 0
    i = 0
    in_fence = False
    fence_char = ""

    def nid() -> str:
        return f"n{idx:04d}"

    def content_slug(prefix: str, content: str) -> str:
        # 标识由内容派生：前置插入/删除其它节点不会改变本节点 slug，
        # 这是“角标按语义节点”能跨编辑稳定的前提。
        return f"{prefix}-{_sha12(_normalize_text(content))[:10]}"

    def span_of(start_line: int, end_line: int) -> tuple[int, int]:
        start = line_offsets[start_line]
        end = line_offsets[end_line] + len(lines[end_line])
        return (start, max(start, end))

    n = len(lines)
    while i < n:
        line = lines[i]
        fence = _FENCE_RE.match(line)

        if fence and not in_fence:
            _, marker, _ = fence.groups()
            in_fence = True
            fence_char = marker[0]
            start_line = i
            i += 1
            while i < n:
                inner_fence = _FENCE_RE.match(lines[i])
                if inner_fence and inner_fence.group(2)[0] == fence_char:
                    i += 1
                    in_fence = False
                    break
                i += 1
            block = lines[start_line:i]
            nodes.append(
                SemanticNode(
                    id=nid(),
                    type="code",
                    text="\n".join(block),
                    slug=content_slug("code", "\n".join(block)),
                    span=span_of(start_line, i - 1),
                )
            )
            idx += 1
            continue

        if not line.strip():
            i += 1
            continue

        m_head = _HEADING_RE.match(line)
        m_list = _LIST_RE.match(line)
        m_quote = _QUOTE_RE.match(line)
        start_line = i

        if m_head:
            nodes.append(
                SemanticNode(
                    id=nid(),
                    type="heading",
                    text=m_head.group(2).strip(),
                    level=len(m_head.group(1)),
                    slug=_slugify(m_head.group(2).strip()),
                    span=span_of(start_line, i),
                )
            )
            idx += 1
            i += 1
            continue

        if m_list:
            nodes.append(
                SemanticNode(
                    id=nid(),
                    type="list_item",
                    text=m_list.group(1).strip(),
                    slug=content_slug("li", m_list.group(1).strip()),
                    span=span_of(start_line, i),
                )
            )
            idx += 1
            i += 1
            continue

        if m_quote:
            buf = [m_quote.group(1).strip()]
            i += 1
            while i < n and _QUOTE_RE.match(lines[i]):
                buf.append(_QUOTE_RE.match(lines[i]).group(1).strip())
                i += 1
            nodes.append(
                SemanticNode(
                    id=nid(),
                    type="quote",
                    text="\n".join(buf),
                    slug=content_slug("quote", "\n".join(buf)),
                    span=span_of(start_line, i - 1),
                )
            )
            idx += 1
            continue

        # 段落：吞到空行或块级标记为止
        buf = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            if (
                not nxt.strip()
                or _HEADING_RE.match(nxt)
                or _LIST_RE.match(nxt)
                or _QUOTE_RE.match(nxt)
                or _FENCE_RE.match(nxt)
            ):
                break
            buf.append(nxt)
            i += 1
        nodes.append(
            SemanticNode(
                id=nid(),
                type="paragraph",
                text=" ".join(x.strip() for x in buf),
                slug=content_slug("p", " ".join(x.strip() for x in buf)),
                span=span_of(start_line, i - 1),
            )
        )
        idx += 1

    return nodes



def _strip_markers(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    for m in _CITE_MARK_RE.finditer(text):
        found.append(m.group(1) or m.group(2))
    return _CITE_MARK_RE.sub("", text).strip(), found


def stc_anchor_semantic(answer: Any, citations: Any = None) -> dict[str, Any]:
    """把引用角标从字符位置重挂到语义节点。

    支持两种输入：
      - 行内角标 [1]/[^1]/【1】：解析后从展示文本剥离，挂到所在节点；
      - 带 pos 的引用记录：按 span 找到包含该位置的节点，只保留 node_id，
        这样后续在前面插入新段落也不会让角标整体错位。
    """
    if isinstance(answer, StreamCiteDocument):
        markdown_text = answer.text
        raw_citations = citations if citations is not None else answer.citations
    elif isinstance(answer, dict):
        markdown_text = str(answer.get("text", ""))
        raw_citations = (
            citations
            if citations is not None
            else answer.get("citations", [])
        )
    else:
        markdown_text = str(answer or "")
        raw_citations = citations or []

    nodes = _parse_semantic_nodes(markdown_text)
    out_citations: list[Citation] = []
    inline_count = 0

    # 1) 行内角标 -> 节点
    for node in nodes:
        clean, refs = _strip_markers(node.text)
        node.text = clean
        for ref in refs:
            inline_count += 1
            node.citations.append(str(ref))
            out_citations.append(
                Citation(
                    id=str(ref),
                    node_id=node.id,
                    anchor_text=node.text[:80],
                    status="unresolved",
                )
            )

    # 2) 位置型引用 -> 语义节点（丢弃绝对位置依赖）
    pos_records = list(raw_citations) if isinstance(raw_citations, list) else []
    remapped = 0
    for rec in pos_records:
        if isinstance(rec, Citation):
            rec = rec.to_dict()
        cid = str(rec.get("id", rec.get("ref", len(out_citations) + 1)))
        pos = rec.get("pos")
        target: SemanticNode | None = None
        if isinstance(pos, int):
            for node in nodes:
                if node.span[0] <= pos <= node.span[1]:
                    target = node
                    break
            if target is None and nodes:
                target = min(nodes, key=lambda n: abs(n.span[0] - pos))
        elif rec.get("node_id"):
            target = next(
                (n for n in nodes if n.id == rec["node_id"]), None
            )
        if target is not None:
            remapped += 1
            if cid not in target.citations:
                target.citations.append(cid)
            out_citations.append(
                Citation(
                    id=cid,
                    node_id=target.id,
                    source=rec.get("source") or rec.get("source_doc"),
                    anchor_text=str(
                        rec.get("anchor_text") or target.text[:80]
                    ),
                    status=rec.get("status", "unresolved"),
                )
            )
        else:
            out_citations.append(
                Citation(
                    id=cid,
                    node_id=None,
                    source=rec.get("source") or rec.get("source_doc"),
                    anchor_text=str(rec.get("anchor_text", "")),
                    pos=pos,
                    status="unresolved",
                )
            )

    return {
        "nodes": [n.to_dict() for n in nodes],
        "citations": [c.to_dict() for c in out_citations],
        "inline_markers": inline_count,
        "remapped_positions": remapped,
        "position_based_output": False,
    }


# --------------------------------------------------------------------------- #
# 3. 跳转按模糊锚点
# --------------------------------------------------------------------------- #


def _candidate_windows(document: str) -> list[tuple[str, int, int, int]]:
    """返回 (文本, 起始字符, 结束字符, 行号) 候选片段。"""
    windows: list[tuple[str, int, int, int]] = []
    offset = 0
    for lineno, raw in enumerate(document.split("\n")):
        line = raw.strip()
        if line:
            windows.append((line, offset, offset + len(raw), lineno + 1))
        # 句子级切分，适配“源文档一句话被改写”的场景
        for sent in re.split(r"(?<=[。！？.!?])\s+", line):
            sent = sent.strip()
            if len(sent) >= 8:
                windows.append((sent, offset, offset + len(raw), lineno + 1))
        offset += len(raw) + 1
    return windows


def stc_fuzzy_anchor(anchor: Any, document: Any = None, *, threshold: float = 0.6) -> dict[str, Any]:
    """在（可能已更新的）文档中定位锚点。

    依次尝试：node_id/slug 精确命中 -> 归一化子串精确命中 -> 相似度模糊命中。
    任何一步失败都不抛异常，返回 status=not_found 交由降级层处理。
    """
    if isinstance(document, StreamCiteDocument):
        doc_text = document.text
        nodes = document.nodes
    elif isinstance(document, dict):
        doc_text = str(document.get("text", ""))
        nodes = [
            SemanticNode(**{**n, "span": tuple(n.get("span", (0, 0)))})
            if isinstance(n, dict)
            else n
            for n in document.get("nodes", [])
        ]
    else:
        doc_text = str(document or "")
        nodes = []

    if isinstance(anchor, dict):
        anchor_text = str(anchor.get("anchor_text", anchor.get("text", "")))
        node_id = anchor.get("node_id")
        slug = anchor.get("slug")
    else:
        anchor_text = str(anchor or "")
        node_id = slug = None

    norm_anchor = _normalize_text(anchor_text)
    result: dict[str, Any] = {
        "status": "not_found",
        "score": 0.0,
        "line": None,
        "char": None,
        "anchor": anchor_text,
        "anchor_normalized": norm_anchor,
        "matched_text": None,
        "candidates": [],
    }
    if not norm_anchor and not node_id and not slug:
        return result

    # 0) 语义节点 id / slug 命中
    for node in nodes:
        if node_id and node.id == node_id:
            result.update(
                status="exact",
                score=1.0,
                line=doc_text[: node.span[0]].count("\n") + 1,
                char=node.span[0],
                matched_text=node.text,
            )
            return result
        if slug and node.slug == slug:
            result.update(
                status="exact",
                score=1.0,
                line=doc_text[: node.span[0]].count("\n") + 1,
                char=node.span[0],
                matched_text=node.text,
            )
            return result

    norm_doc, index_map = _normalize_index_map(doc_text)
    # 1) 归一化精确子串
    if norm_anchor and norm_anchor in norm_doc:
        norm_idx = norm_doc.index(norm_anchor)
        orig_char = index_map[norm_idx]  # 映射回原文真实字符位置
        line = doc_text[:orig_char].count("\n") + 1
        result.update(
            status="exact",
            score=1.0,
            line=line,
            char=orig_char,
            matched_text=anchor_text,
        )
        return result

    # 2) 模糊匹配：逐候选打分，取最高分
    scored: list[tuple[float, str, int, int, int]] = []
    for text, start, end, lineno in _candidate_windows(doc_text):
        norm_cand = _normalize_text(text)
        if not norm_cand:
            continue
        score = SequenceMatcher(None, norm_anchor, norm_cand).ratio()
        # 一方包含另一方时给予补偿，覆盖“锚点是候选句的子串”的情况
        if norm_anchor and (
            norm_anchor in norm_cand or norm_cand in norm_anchor
        ):
            score = max(score, 0.5 + 0.5 * min(len(norm_anchor), len(norm_cand))
                         / max(len(norm_anchor), len(norm_cand)))
        scored.append((score, text, start, end, lineno))

    scored.sort(key=lambda x: x[0], reverse=True)
    result["candidates"] = [
        {"score": round(s, 4), "text": t[:120], "line": ln}
        for s, t, _st, _en, ln in scored[:3]
    ]
    if scored and scored[0][0] >= threshold:
        score, text, start, _end, lineno = scored[0]
        result.update(
            status="fuzzy",
            score=round(score, 4),
            line=lineno,
            char=start,
            matched_text=text,
        )
    return result


# --------------------------------------------------------------------------- #
# 4. 跟随按用户意图
# --------------------------------------------------------------------------- #


def _event_distance(ev: dict[str, Any]) -> float:
    if "distance" in ev:
        return float(ev["distance"])
    if "distance_from_bottom" in ev:
        return float(ev["distance_from_bottom"])
    scroll_top = float(ev.get("scroll_top", ev.get("scrollTop", 0)) or 0)
    scroll_height = float(ev.get("scroll_height", ev.get("scrollHeight", 0)) or 0)
    client_height = float(ev.get("client_height", ev.get("clientHeight", 0)) or 0)
    return max(0.0, scroll_height - client_height - scroll_top)


def _is_user_event(ev: dict[str, Any]) -> bool:
    if "user" in ev:
        return bool(ev["user"])
    return str(ev.get("type", ev.get("source", "user"))).lower() in (
        "user",
        "wheel",
        "touch",
        "drag",
    )


def stc_follow_intent(
    events: Any, *, threshold: float = 80.0, lock_ms: float = 30000.0
) -> dict[str, Any]:
    """滚动跟随意图状态机。

    规则：
      - 用户在底部（distance <= threshold）：follow=true，未锁定；
      - 用户主动上滑超过 threshold：follow=false 并上锁，新内容到达也不拽回；
      - 程序化（auto）滚动只同步视图，不改变意图；
      - 用户回到底部或显式 resume 才解锁；锁超时仅产生告警，不擅自恢复。
    """
    raw = events if isinstance(events, list) else _as_chunks(events)
    follow = True
    locked = False
    lock_since: float | None = None
    timeline: list[dict[str, Any]] = []
    user_events = 0
    lock_ms_total = 0.0
    prev_ts: float | None = None

    for i, ev in enumerate(raw):
        ev = ev if isinstance(ev, dict) else {"text": str(ev)}
        ts = float(ev.get("ts", i) or 0)
        if prev_ts is not None and locked:
            lock_ms_total += max(0.0, ts - prev_ts)
        prev_ts = ts
        distance = _event_distance(ev)
        is_user = _is_user_event(ev)
        action = str(ev.get("action", "")).lower()
        changed = False

        if action == "resume":
            follow, locked, lock_since = True, False, None
            changed = True
        elif is_user:
            user_events += 1
            if distance <= threshold:
                if not follow or locked:
                    changed = True
                follow, locked, lock_since = True, False, None
            else:
                if follow:
                    changed = True
                follow = False
                locked = True
                lock_since = ts
        # auto 事件：意图不变，仅在 follow 时把视口钉回底部
        pinned = follow and not is_user

        stale_lock = False
        if locked and lock_since is not None and ts - lock_since > lock_ms:
            stale_lock = True

        timeline.append(
            {
                "seq": i,
                "ts": ts,
                "distance": distance,
                "is_user": is_user,
                "follow": follow,
                "locked": locked,
                "intent_changed": changed,
                "pinned_to_bottom": pinned,
                "stale_lock": stale_lock,
            }
        )

    total_span = 0.0
    if len(timeline) >= 2:
        total_span = timeline[-1]["ts"] - timeline[0]["ts"]
    return {
        "timeline": timeline,
        "follow": follow,
        "locked": locked,
        "user_event_count": user_events,
        "event_count": len(timeline),
        "lock_ratio": round(
            (lock_ms_total / total_span) if total_span > 0 else 0.0, 4
        ),
        "lock_ms": round(lock_ms_total, 2),
    }


# --------------------------------------------------------------------------- #
# 5. 图片按占位预留
# --------------------------------------------------------------------------- #


def _parse_dimensions(url: str, title: str | None, attrs: dict[str, str] | None):
    width = height = None
    if attrs:
        width = int(attrs["width"]) if attrs.get("width", "").isdigit() else None
        height = int(attrs["height"]) if attrs.get("height", "").isdigit() else None
    if width is None and height is None and title:
        m = _WH_RE.search(title)
        if m:
            width, height = int(m.group(1)), int(m.group(2))
    if width is None and height is None and url:
        m_wh = re.search(r"[?&](?:w|width)=(\d+).*?(?:&|$)(?:h|height)=(\d+)", url)
        if m_wh:
            width, height = int(m_wh.group(1)), int(m_wh.group(2))
    return width, height


def _placeholder_block(ph: ImagePlaceholder) -> str:
    style = f"aspect-ratio:{ph.aspect_ratio:.4f}".rstrip("0").rstrip(".")
    offline = " data-offline=\"1\"" if ph.offline else ""
    return (
        f"<!-- stc-image id={ph.id} aspect={ph.aspect_ratio:.4f} "
        f"offline={int(ph.offline)} -->\n"
        f"<figure class=\"stc-image-placeholder\" data-stc-id=\"{ph.id}\""
        f"{offline} style=\"{style};min-height:0\">\n"
        f"  <div class=\"stc-image-skeleton\" role=\"img\" "
        f"aria-label=\"{ph.alt or 'image'}\"></div>\n"
        f"  <figcaption>{ph.alt}</figcaption>\n"
        f"</figure>"
    )


def stc_image_reserve(markdown: Any, *, offline: bool = False, default_aspect: float = 16 / 9) -> dict[str, Any]:
    """为外链图片预留固定宽高比的占位盒。

    离线时不依赖外链也能保留版式：替换为同尺寸骨架，高度不塌陷；
    在线时保留原始 URL 记录，渲染层可在占位盒内懒加载。
    """
    if isinstance(markdown, StreamCiteDocument):
        text = markdown.text
    elif isinstance(markdown, dict):
        text = str(markdown.get("text", ""))
    else:
        text = str(markdown or "")

    placeholders: list[ImagePlaceholder] = []
    counter = 0

    def _reserve(alt: str, url: str, title: str | None, attrs: dict[str, str] | None):
        nonlocal counter
        counter += 1
        width, height = _parse_dimensions(url, title, attrs)
        if width and height:
            aspect = round(width / height, 4)
        else:
            aspect = round(default_aspect, 4)
        ph = ImagePlaceholder(
            id=f"img{counter:03d}",
            alt=alt or "",
            url=url,
            aspect_ratio=aspect,
            width=width,
            height=height,
            offline=bool(offline),
        )
        placeholders.append(ph)
        return _placeholder_block(ph)

    def _html_sub(m: re.Match) -> str:
        tag = m.group(0)
        attrs = dict(_ATTR_RE.findall(tag))
        return _reserve(
            attrs.get("alt", ""),
            attrs.get("src", ""),
            attrs.get("title"),
            attrs,
        )

    def _md_sub(m: re.Match) -> str:
        return _reserve(
            m.group("alt"), m.group("url"), m.group("title"), None
        )

    rewritten = _IMG_HTML_RE.sub(_html_sub, text)
    rewritten = _IMG_MD_RE.sub(_md_sub, rewritten)

    # 校验：每个占位都带 aspect-ratio，即布局高度已预留，离线不会塌陷
    reserved_ok = all(p.reserved and p.aspect_ratio > 0 for p in placeholders)
    return {
        "markdown": rewritten,
        "placeholders": [p.to_dict() for p in placeholders],
        "image_count": len(placeholders),
        "offline_count": sum(1 for p in placeholders if p.offline),
        "layout_reserved": reserved_ok,
    }


# --------------------------------------------------------------------------- #
# 6. 提交按稳定帧
# --------------------------------------------------------------------------- #


def stc_stable_frame(frames: Any, *, debounce_ms: float = 50.0) -> dict[str, Any]:
    """去抖 + 内容哈希去重，只提交稳定帧。

    高频增量不断重置空闲计时器；静默超过 debounce_ms 或流结束才落帧；
    相邻同哈希帧合并。每帧带 seq 与内容哈希，供确定性校验与回放。
    """
    norm = _as_chunks(frames)
    committed: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    dropped = 0

    def content_of(item: dict[str, Any]) -> str:
        return str(item.get("text", item.get("content", "")))

    for item in norm:
        ts = item.get("ts")
        ts = float(ts) if ts is not None else float(item["seq"])
        content = content_of(item)
        h = _sha12(content)
        if pending is None:
            pending = {"ts": ts, "content": content, "hash": h}
            continue
        if h == pending["hash"]:
            # 同内容抖动：去重，仅刷新时间窗
            dropped += 1
            pending["ts"] = ts
            continue
        if ts - pending["ts"] <= debounce_ms:
            # 去抖窗口内发生变化：旧帧作废，计时器重置
            dropped += 1
            pending = {"ts": ts, "content": content, "hash": h}
        else:
            committed.append(
                {
                    "seq": len(committed) + 1,
                    "ts": pending["ts"],
                    "content": pending["content"],
                    "hash": pending["hash"],
                    "reason": "debounce",
                }
            )
            pending = {"ts": ts, "content": content, "hash": h}

    if pending is not None:
        committed.append(
            {
                "seq": len(committed) + 1,
                "ts": pending["ts"],
                "content": pending["content"],
                "hash": pending["hash"],
                "reason": "end",
            }
        )

    total = len(norm)
    return {
        "frames": committed,
        "committed": len(committed),
        "dropped": dropped,
        "input_count": total,
        "coalesce_ratio": round(
            (dropped / total) if total else 0.0, 4
        ),
        "stable": all(
            committed[i]["hash"] != committed[i - 1]["hash"]
            for i in range(1, len(committed))
        ),
    }


# --------------------------------------------------------------------------- #
# 7. 装载
# --------------------------------------------------------------------------- #


def load_streamcite(source: Any) -> StreamCiteDocument:
    """把 JSON / dict / Markdown 文本 / 路径 / 增量列表归一化为文档模型。"""
    doc = StreamCiteDocument()
    if source is None or isinstance(source, (int, float, bool)):
        doc.meta["loaded"] = "empty"
        return doc
    if isinstance(source, StreamCiteDocument):
        return source

    data: Any = source
    if isinstance(source, str):
        path_candidate = source if len(source) < 4096 else ""
        if path_candidate and os.path.isfile(path_candidate):
            with open(path_candidate, "r", encoding="utf-8") as fh:
                data = fh.read()
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except (json.JSONDecodeError, ValueError):
                doc.chunks = _as_chunks(data)
                doc.text = data
                doc.meta["loaded"] = "markdown"
                return doc

    if isinstance(data, dict):
        doc.chunks = _as_chunks(data.get("chunks")) or _as_chunks(data.get("text"))
        doc.text = str(data.get("text", "") or "")
        if not doc.text and doc.chunks:
            doc.text = "".join(c["text"] for c in doc.chunks)
        doc.source_docs = dict(data.get("source_docs", {}) or {})
        doc.held = str(data.get("held", "") or "")
        doc.meta.update(data.get("meta", {}) or {})
        for c in data.get("citations", []) or []:
            if isinstance(c, dict):
                doc.citations.append(Citation(**c))
        for im in data.get("images", []) or []:
            if isinstance(im, dict):
                doc.images.append(ImagePlaceholder(**im))
        doc.frames = list(data.get("frames", []) or [])
        doc.scroll_events = list(data.get("scroll_events", []) or [])
        doc.meta.setdefault("loaded", "dict")
        return doc

    if isinstance(data, list):
        doc.chunks = _as_chunks(data)
        doc.text = "".join(c["text"] for c in doc.chunks)
        doc.meta["loaded"] = "chunks"
        return doc

    doc.meta["loaded"] = "empty"
    return doc


# --------------------------------------------------------------------------- #
# 8. 构建管线
# --------------------------------------------------------------------------- #


def build_streamcite(raw: Any, source_docs: dict[str, str] | None = None) -> StreamCiteDocument:
    """完整管线：增量缓冲 -> 语义节点/角标 -> 图片占位 -> 稳定帧。"""
    doc = load_streamcite(raw)
    if source_docs:
        doc.source_docs.update(source_docs)

    # 1) 增量缓冲
    buf_result = stc_incremental_buffer(doc.chunks or [{"text": doc.text}])
    doc.buffer_events = buf_result["events"]
    doc.held = buf_result["held"]
    doc.text = buf_result["flushed"] or doc.text

    # 2) 语义节点 + 角标挂载
    sem = stc_anchor_semantic(doc.text, doc.citations)
    doc.nodes = [
        SemanticNode(
            id=n["id"],
            type=n["type"],
            text=n["text"],
            level=n["level"],
            slug=n["slug"],
            span=tuple(n["span"]),
            citations=n["citations"],
        )
        for n in sem["nodes"]
    ]
    doc.citations = [Citation(**c) for c in sem["citations"]]

    # 3) 图片占位预留
    img_result = stc_image_reserve(doc.text)
    doc.images = [ImagePlaceholder(**p) for p in img_result["placeholders"]]
    doc.text = img_result["markdown"]

    # 4) 稳定帧（基于原始增量的时间戳，若有）
    frame_input = [
        {"seq": c["seq"], "text": c["text"], "ts": c.get("ts", c["seq"])}
        for c in doc.chunks
    ] or [{"seq": 0, "text": doc.text, "ts": 0}]
    doc.frames = stc_stable_frame(frame_input)["frames"]
    doc.meta["buffered"] = True
    return doc


# --------------------------------------------------------------------------- #
# 9. 渲染
# --------------------------------------------------------------------------- #


def _render_markdown(doc: StreamCiteDocument, offline: bool) -> str:
    parts: list[str] = []
    cite_by_node: dict[str, list[Citation]] = {}
    for c in doc.citations:
        cite_by_node.setdefault(c.node_id or "", []).append(c)

    for node in doc.nodes:
        chips = "".join(f"[{cid}]" for cid in node.citations)
        if node.type == "heading":
            parts.append(f"{'#' * node.level} {node.text}{chips}")
        elif node.type == "list_item":
            parts.append(f"- {node.text}{chips}")
        elif node.type == "quote":
            parts.append(
                "\n".join(f"> {line}" for line in node.text.split("\n")) + chips
            )
        elif node.type == "code":
            parts.append(node.text)
        else:
            parts.append(f"{node.text}{chips}")
        parts.append("")

    body = "\n".join(parts).rstrip("\n")
    if doc.images:
        blocks = "\n\n".join(
            _placeholder_block(
                ImagePlaceholder(
                    id=p.id,
                    alt=p.alt,
                    url=p.url,
                    aspect_ratio=p.aspect_ratio,
                    width=p.width,
                    height=p.height,
                    offline=offline or p.offline,
                )
            )
            for p in doc.images
        )
        body = (body + "\n\n" + blocks).strip()
    return body


def _render_html(doc: StreamCiteDocument, offline: bool) -> str:
    out: list[str] = ["<article class=\"stc-answer\">"]
    for node in doc.nodes:
        chips = "".join(
            f'<sup class="stc-cite" data-node="{node.id}">[{cid}]</sup>'
            for cid in node.citations
        )
        if node.type == "heading":
            out.append(f"<h{node.level}>{node.text}{chips}</h{node.level}>")
        elif node.type == "list_item":
            out.append(f"<li>{node.text}{chips}</li>")
        elif node.type == "quote":
            out.append(f"<blockquote>{node.text}{chips}</blockquote>")
        elif node.type == "code":
            out.append(f"<pre><code>{node.text}</code></pre>")
        else:
            out.append(f"<p>{node.text}{chips}</p>")
    for p in doc.images:
        out.append(
            f'<figure class="stc-image-placeholder" data-stc-id="{p.id}" '
            f'data-offline="{int(offline or p.offline)}" '
            f'style="aspect-ratio:{p.aspect_ratio}"><div class="stc-image-skeleton">'
            f'</div><figcaption>{p.alt}</figcaption></figure>'
        )
    out.append("</article>")
    return "\n".join(out)


def render_streamcite(doc: Any, *, mode: str = "markdown", offline: bool = False) -> dict[str, Any]:
    """把文档渲染为 markdown / html / segments；离线时图片只出骨架。"""
    if not isinstance(doc, StreamCiteDocument):
        doc = load_streamcite(doc)
    if mode == "html":
        text = _render_html(doc, offline)
    elif mode == "segments":
        return {
            "mode": "segments",
            "segments": [n.to_dict() for n in doc.nodes],
            "images": [p.to_dict() for p in doc.images],
        }
    elif mode == "markdown":
        text = _render_markdown(doc, offline)
    else:
        raise ValueError(f"unknown render mode: {mode}")
    return {
        "mode": mode,
        "text": text,
        "offline": offline,
        "node_count": len(doc.nodes),
        "image_count": len(doc.images),
        "hash": _sha12(text),
    }


# --------------------------------------------------------------------------- #
# 10. 校验
# --------------------------------------------------------------------------- #


def validate_streamcite(doc: Any) -> dict[str, Any]:
    """结构校验：节点 id 唯一、引用必须指向存在的节点、锚点非空、图片 URL 合法。"""
    if not isinstance(doc, StreamCiteDocument):
        doc = load_streamcite(doc)
    errors: list[str] = []
    warnings: list[str] = []

    ids = [n.id for n in doc.nodes]
    if len(ids) != len(set(ids)):
        errors.append("duplicate node ids detected")
    id_set = set(ids)

    if not doc.nodes and doc.text:
        warnings.append("text present but no semantic nodes parsed")
    if not doc.text:
        warnings.append("empty answer text")

    for c in doc.citations:
        if c.node_id and c.node_id not in id_set:
            errors.append(f"citation {c.id} points to missing node {c.node_id}")
        if not c.anchor_text and not c.node_id:
            errors.append(f"citation {c.id} has neither anchor_text nor node_id")
        if c.node_id is None:
            warnings.append(f"citation {c.id} is not attached to any semantic node")

    for p in doc.images:
        if not p.url:
            errors.append(f"image {p.id} missing url")
        if p.aspect_ratio <= 0:
            errors.append(f"image {p.id} has non-positive aspect ratio")

    for i, frame in enumerate(doc.frames):
        if "hash" not in frame or "seq" not in frame:
            errors.append(f"frame #{i} missing seq/hash")
        if i > 0 and doc.frames[i - 1].get("hash") == frame.get("hash"):
            warnings.append(f"consecutive frames share hash at seq {frame.get('seq')}")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "node_count": len(doc.nodes),
        "citation_count": len(doc.citations),
        "image_count": len(doc.images),
    }


# --------------------------------------------------------------------------- #
# 11. 指标
# --------------------------------------------------------------------------- #


def metrics_streamcite(doc: Any) -> dict[str, Any]:
    """汇总缓冲、锚点、滚动、图片、帧五个维度的运行指标。"""
    if not isinstance(doc, StreamCiteDocument):
        doc = load_streamcite(doc)

    total_in = sum(len(c["text"]) for c in doc.chunks) or len(doc.text)
    held_chars = len(doc.held)
    anchor_status = {"exact": 0, "fuzzy": 0, "not_found": 0}
    for m in doc.anchor_matches:
        anchor_status[m.get("status", "not_found")] = (
            anchor_status.get(m.get("status", "not_found"), 0) + 1
        )
    cite_status: dict[str, int] = {}
    for c in doc.citations:
        cite_status[c.status] = cite_status.get(c.status, 0) + 1

    scroll = stc_follow_intent(doc.scroll_events) if doc.scroll_events else None
    frame_input = len(doc.frames)
    dropped = sum(1 for f in doc.frames if f.get("reason") == "debounce")

    return {
        "buffer": {
            "chunks": len(doc.chunks),
            "flush_events": len(doc.buffer_events),
            "held_chars": held_chars,
            "held_ratio": round(held_chars / total_in, 4) if total_in else 0.0,
            "in_fence": any(ev.get("in_fence") for ev in doc.buffer_events),
        },
        "anchors": {
            "citations": len(doc.citations),
            "by_status": cite_status,
            "match_runs": anchor_status,
        },
        "scroll": {
            "events": scroll["event_count"] if scroll else 0,
            "locked": scroll["locked"] if scroll else False,
            "lock_ratio": scroll["lock_ratio"] if scroll else 0.0,
        },
        "images": {
            "total": len(doc.images),
            "offline": sum(1 for p in doc.images if p.offline),
            "layout_reserved": all(p.reserved for p in doc.images),
        },
        "frames": {
            "committed": frame_input,
            "dropped_markers": dropped,
            "stable_hashes": len({f.get("hash") for f in doc.frames}),
        },
    }


# --------------------------------------------------------------------------- #
# 12. 审计
# --------------------------------------------------------------------------- #


def audit_streamcite(doc: Any, source_docs: dict[str, str] | None = None) -> dict[str, Any]:
    """逐条把引用锚点解析到源文档，标记 exact/fuzzy/unresolved/source-missing。"""
    if not isinstance(doc, StreamCiteDocument):
        doc = load_streamcite(doc)
    sources = dict(doc.source_docs)
    if source_docs:
        sources.update(source_docs)

    resolved: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for c in doc.citations:
        source_name = c.source or "default"
        source_text = sources.get(source_name)
        if source_text is None:
            unresolved.append(
                {
                    "citation": c.id,
                    "node_id": c.node_id,
                    "reason": "source-missing",
                    "source": source_name,
                }
            )
            c.status = "unresolved"
            continue
        match = stc_fuzzy_anchor(
            {"anchor_text": c.anchor_text, "node_id": c.node_id}, source_text
        )
        doc.anchor_matches.append(match)
        record = {
            "citation": c.id,
            "node_id": c.node_id,
            "source": source_name,
            "status": match["status"],
            "score": match["score"],
            "line": match["line"],
        }
        if match["status"] in ("exact", "fuzzy"):
            c.status = match["status"]
            resolved.append(record)
        else:
            c.status = "unresolved"
            unresolved.append({**record, "reason": "anchor-not-found"})

    return {
        "ok": not unresolved,
        "resolved": resolved,
        "unresolved": unresolved,
        "counts": {
            "exact": sum(1 for r in resolved if r["status"] == "exact"),
            "fuzzy": sum(1 for r in resolved if r["status"] == "fuzzy"),
            "unresolved": len(unresolved),
        },
    }


# --------------------------------------------------------------------------- #
# 13. 降级
# --------------------------------------------------------------------------- #


def fallback_streamcite(doc: Any, *, error: str | None = None) -> dict[str, Any]:
    """优雅降级：离线图片转骨架、失效锚点退文本角标、截断流安全闭合。"""
    if not isinstance(doc, StreamCiteDocument):
        doc = load_streamcite(doc)
    degraded = copy.deepcopy(doc)
    actions: list[str] = []
    kind = (error or degraded.meta.get("error") or "generic").lower()

    if kind in ("offline", "network", "generic") or any(
        p.offline for p in degraded.images
    ):
        for p in degraded.images:
            if not p.offline:
                p.offline = True
                actions.append(f"image {p.id} -> offline skeleton")
        degraded.meta["offline"] = True

    if kind in ("anchor-stale", "generic"):
        for c in degraded.citations:
            if c.status in ("unresolved", "") or not c.status:
                source_text = degraded.source_docs.get(c.source or "default")
                if source_text and c.anchor_text:
                    match = stc_fuzzy_anchor(c.anchor_text, source_text)
                    if match["status"] == "fuzzy":
                        c.status = "fuzzy"
                        c.anchor_text = match["matched_text"] or c.anchor_text
                        actions.append(f"citation {c.id} -> fuzzy anchor")
                        continue
                c.status = "text-only"
                actions.append(f"citation {c.id} -> text-only chip")

    if kind in ("stream-truncated", "generic") and degraded.held:
        # 截断的 held 内容按代码块安全闭合，不丢字也不渲染半截围栏
        tail = degraded.held
        if not _FENCE_RE.match(tail):
            tail = "```\n" + tail + "\n```"
        degraded.text = (degraded.text + "\n\n" + tail).strip()
        degraded.held = ""
        # 重新解析语义节点，否则渲染层只看到旧 nodes、新闭合的代码块不会出现
        degraded.nodes = _parse_semantic_nodes(degraded.text)
        actions.append("truncated stream -> closed code block")

    degraded.meta["degraded"] = True
    degraded.meta["fallback_error"] = kind
    return {
        "doc": degraded,
        "degraded": bool(actions),
        "actions": actions,
        "renderable": render_streamcite(degraded)["text"],
    }


# --------------------------------------------------------------------------- #
# 14. 确定性
# --------------------------------------------------------------------------- #


def determinism_streamcite(raw: Any, *, runs: int = 3) -> dict[str, Any]:
    """同一输入多次构建+渲染，输出哈希必须完全一致。"""
    if runs < 2:
        runs = 2
    hashes: list[str] = []
    outputs: list[str] = []
    for _ in range(runs):
        built = build_streamcite(copy.deepcopy(raw))
        rendered = render_streamcite(built)
        hashes.append(rendered["hash"])
        outputs.append(rendered["text"])
    stable = len(set(hashes)) == 1
    return {
        "stable": stable,
        "runs": runs,
        "hashes": hashes,
        "output": outputs[0],
    }


# --------------------------------------------------------------------------- #
# 15. 回放
# --------------------------------------------------------------------------- #


def replay_streamcite(events: Any, *, speed: float = 1.0) -> dict[str, Any]:
    """按虚拟时钟确定性回放帧日志或滚动事件，重建当时的状态序列。"""
    if speed <= 0:
        raise ValueError("speed must be positive")
    if isinstance(events, StreamCiteDocument):
        scroll = events.scroll_events
        frames = events.frames
        raw = scroll or frames
    elif isinstance(events, dict):
        scroll = events.get("scroll_events", [])
        frames = events.get("frames", [])
        raw = scroll or frames or _as_chunks(events)
    else:
        raw = list(events) if isinstance(events, list) else _as_chunks(events)
        scroll = []
        frames = []

    # 裸 list 时按字段特征自动识别：带滚动几何/动作字段的视为滚动事件
    scroll_keys = {
        "distance", "distance_from_bottom", "scroll_top", "scrollTop",
        "scroll_height", "scrollHeight", "client_height", "clientHeight",
        "action",
    }
    if not scroll and raw and all(isinstance(e, dict) for e in raw):
        if any(scroll_keys & set(e.keys()) for e in raw):
            scroll = list(raw)

    timeline: list[dict[str, Any]] = []
    base_ts = None
    if scroll:
        states = stc_follow_intent(scroll)
        for item in states["timeline"]:
            ts = item["ts"]
            if base_ts is None:
                base_ts = ts
            timeline.append(
                {
                    "virtual_ts": round((ts - base_ts) / speed, 3),
                    "kind": "scroll",
                    "state": item,
                }
            )
    else:
        source = frames or raw
        for i, item in enumerate(source):
            item = item if isinstance(item, dict) else {"content": str(item)}
            ts = float(item.get("ts", i) or 0)
            if base_ts is None:
                base_ts = ts
            timeline.append(
                {
                    "virtual_ts": round((ts - base_ts) / speed, 3),
                    "kind": "frame",
                    "state": {
                        "seq": item.get("seq", i + 1),
                        "hash": item.get("hash", _sha12(str(item.get("content", "")))),
                        "reason": item.get("reason", "replay"),
                    },
                }
            )

    duration = (
        round((timeline[-1]["virtual_ts"] - timeline[0]["virtual_ts"]), 3)
        if len(timeline) >= 2
        else 0.0
    )
    digest = _sha12(json.dumps(timeline, sort_keys=True, ensure_ascii=False))
    return {
        "timeline": timeline,
        "duration_ms": duration,
        "speed": speed,
        "event_count": len(timeline),
        "digest": digest,
    }
