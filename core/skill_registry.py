from pathlib import Path
import re

class SkillRegistry:
    def __init__(self, directory):
        self.directory = Path(directory)

    def discover(self):
        result = {}
        for file in sorted(self.directory.glob('*/SKILL.md')):
            text = file.read_text(encoding='utf-8')
            name = re.search(r'^name:\s*(.+)$', text, re.M)
            description = re.search(r'^description:\s*(.+)$', text, re.M)
            if name and description and name.group(1).strip() == file.parent.name:
                result[file.parent.name] = {'description': description.group(1).strip(), 'instructions': text}
        return result
