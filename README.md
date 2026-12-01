# pairwise-ime-keyboard-inset

## 领域

应用开发

## 主题

软键盘避让与光标可见

## 说明

避让按可见区域重算、高度按变化回调更新、滚动按光标位置对齐。

## 目录

- `mobile/__init__.py`
- `mobile/kbdinset.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_kbdinset.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
