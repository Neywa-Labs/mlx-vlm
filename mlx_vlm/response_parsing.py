"""Response-template compatibility shared by processors and tokenizers."""

from functools import wraps

from transformers.utils.chat_parsing.response_templates import load_response_template


def _normalize_template(template):
    """Copy legacy text-field joins out of the Transformers schema."""
    if not isinstance(template, dict):
        return template, {}
    fields = {}
    joiners = {}
    changed = False
    for name, field in template.get("fields", {}).items():
        if (
            isinstance(field, dict)
            and field.get("content", "text") == "text"
            and isinstance(field.get("join"), str)
        ):
            changed = True
            if field.get("repeats"):
                joiners[name] = field["join"]
            field = {key: value for key, value in field.items() if key != "join"}
        fields[name] = field
    return ({**template, "fields": fields} if changed else template), joiners


def _join_fields(parsed, joiners):
    if isinstance(parsed, list):
        return [_join_fields(message, joiners) for message in parsed]
    if not isinstance(parsed, dict):
        return parsed
    parsed = dict(parsed)
    for name, separator in joiners.items():
        value = parsed.get(name)
        if isinstance(value, list) and all(isinstance(part, str) for part in value):
            parsed[name] = separator.join(value)
    return parsed


class _JoinedResponseParser:
    """Preserve legacy joins in both incremental events and the final message."""

    def __init__(self, parser, joiners):
        self._parser = parser
        self._joiners = joiners
        self._opened_fields = {
            event.get("field")
            for event in parser.initial_events
            if event.get("type") == "region_open"
        }

    def __getattr__(self, name):
        return getattr(self._parser, name)

    def _join_events(self, events):
        result = []
        for event in events:
            result.append(event)
            if event.get("type") == "region_open":
                field = event.get("field")
                separator = self._joiners.get(field, "")
                if field in self._opened_fields and separator:
                    result.append(
                        {"type": "region_chunk", "field": field, "text": separator}
                    )
                self._opened_fields.add(field)
        return result

    def feed(self, text):
        return self._join_events(self._parser.feed(text))

    def finalize(self):
        message, events = self._parser.finalize()
        return _join_fields(message, self._joiners), self._join_events(events)


def configure_response_parsing(tokenizer):
    """Install per-tokenizer compatibility without changing saved metadata.

    ProcessorMixin.parse_response delegates to this tokenizer, so direct
    processor callers and server callers share the same behavior. Explicit
    schemas, batched responses, prefix context and tools retain the underlying
    tokenizer's API. Repeated calls do not stack wrappers.
    """
    parse = getattr(tokenizer, "parse_response", None)
    if callable(parse) and not getattr(parse, "_mlx_response_parsing", False):

        @wraps(parse)
        def parse_response(response, schema=None, **kwargs):
            source = (
                schema
                if schema is not None
                else getattr(tokenizer, "response_template", None)
            )
            template, joiners = _normalize_template(source)
            if schema is None and template is source:
                return parse(response, **kwargs)
            return _join_fields(parse(response, template, **kwargs), joiners)

        parse_response._mlx_response_parsing = True
        tokenizer.parse_response = parse_response

    get_parser = getattr(tokenizer, "get_response_parser", None)
    if callable(get_parser) and not getattr(get_parser, "_mlx_response_parsing", False):

        @wraps(get_parser)
        def get_response_parser(response_template=None, **kwargs):
            source = (
                response_template
                if response_template is not None
                else getattr(tokenizer, "response_template", None)
            )
            template, joiners = _normalize_template(source)
            if response_template is None and template is source:
                return get_parser(**kwargs)
            parser = get_parser(template, **kwargs)
            return _JoinedResponseParser(parser, joiners) if joiners else parser

        get_response_parser._mlx_response_parsing = True
        tokenizer.get_response_parser = get_response_parser
    return tokenizer


def response_template_prefix(template, prompt):
    """Keep prompt-opened regions without treating an unanchored prompt as output."""
    if not prompt:
        return ""
    template, _ = _normalize_template(template)
    return (
        prompt
        if load_response_template(template).start_anchor_re.search(prompt)
        else ""
    )
