from pathlib import Path
import re

src = Path(r"C:\Users\NRIINF~1\AppData\Local\Temp\opencode\main.py").read_text(encoding="utf-8")
match = re.search(r'WEB_UI = r"""(.*?)"""', src, re.S)
html = match.group(1)
js = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
Path(r"C:\Users\NRIINF~1\AppData\Local\Temp\opencode\ui_check.js").write_text(js, encoding="utf-8")
