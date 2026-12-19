import re

ALLOWED = {
    'lakehouse': {'lake_list', 'lake_schema', 'lake_select'},
    'sql': {'sql_schema', 'sql_select'},
    'python': {'profile_file'},
    'rag': {'rag_search', 'ingest_document'},
    'data_modeling': {'profile_file'},
    'databricks': {'rag_search'},
    'web_search': set(),
}

def validate_selection(choice, discovered):
    if not isinstance(choice, dict):
        raise ValueError('Selection must be an object')
    skill, tool = choice.get('skill'), choice.get('tool')
    if skill not in discovered or tool not in ALLOWED.get(skill, set()):
        raise ValueError('Unknown or unauthorized skill/tool selection')
    arg = choice.get('argument', '')
    if not isinstance(arg, str) or len(arg) > 5000:
        raise ValueError('Invalid tool argument')
    return skill, tool, arg

def verified_citations(answer, sources):
    allowed = {item['id'] for item in sources}
    cited = set(re.findall(r'\[source:([^\]]+)\]', answer))
    return bool(cited) and cited <= allowed
