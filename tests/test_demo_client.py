from demo_client import cells, pad, shorten, wrap


def test_cells_counts_cjk_as_two():
    assert cells("abc") == 3
    assert cells("中文") == 4
    assert cells("HTTPX 超时") == 10


def test_wrap_respects_display_width():
    lines = wrap("默认超时为五秒。" * 10, indent="  ", width=30)
    assert all(cells(line) <= 30 for line in lines)
    assert "".join(line[2:] for line in lines) == "默认超时为五秒。" * 10
    assert wrap("第一行\n第二行") == ["  第一行", "  第二行"]


def test_wrap_keeps_english_words_whole():
    text = "HTTPX 默认对所有网络操作设置超时，网络不活动的默认超时为 5 秒，超过后会抛出 TimeoutException [S1][S2]。"
    lines = wrap(text, indent="  ", width=40)
    assert all(cells(line) <= 40 for line in lines)
    words = " ".join(lines).split()
    assert "HTTPX" in words and "TimeoutException" in words
    # 超长单词才硬断
    assert all(cells(line) <= 12 for line in wrap("a" * 30, indent="", width=12))


def test_wrap_never_starts_line_with_punctuation():
    lines = wrap("资料只涉及代理、环境变量、SOCKS 支持和重定向等内容，因此无法据此回答该问题。", indent="", width=14)
    assert all(line[0] not in "，。、；：？！" for line in lines)
    assert all(cells(line) <= 16 for line in lines)  # 标点最多挂出两格


def test_shorten_and_pad():
    assert cells(shorten("By default HTTPX will not follow redirects " * 5, 40)) <= 40
    assert shorten("短句", 40) == "短句"
    assert cells(pad("检索", 10)) == 10
