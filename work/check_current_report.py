"""Read-only link and Markdown checks, without fixed layout counts."""
from pathlib import Path
import json
import re

root = Path(__file__).resolve().parent.parent
report = root / 'report.md'
text = report.read_text(encoding='utf8')
links = [target for target in re.findall(r'\]\(([^)]+)\)', text)
         if not target.startswith(('http:', 'https:', '#', 'mailto:'))]
missing = [target for target in links
           if not (report.parent / target.split('#', 1)[0]).exists()]
checks = {
    'local_links': len(links),
    'missing_links': missing,
    'math_delimiters': text.count('$$'),
    'figures': len(re.findall(r'^!\[', text, re.M)),
    'words': len(text.split()),
}
print(json.dumps(checks, indent=2))
assert not missing
assert checks['math_delimiters'] % 2 == 0
