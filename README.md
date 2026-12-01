# pairwise-streaming-answer-citations

## 领域

应用开发

## 主题

流式回答渲染与引用锚点

## 说明

渲染按增量缓冲、角标按语义节点、跳转按模糊锚点。

## 目录

- `ai/__init__.py`
- `ai/streamcite.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_streamcite.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
