"""Encode flow YAML while preserving `on` as a string in YAML 1.1 readers."""

import yaml  # type: ignore[import-untyped]


class FlowDumper(yaml.SafeDumper):
    """Safe dumper using a quoted `on` key in workflow documents."""

    def represent_str(self, data: str) -> yaml.nodes.ScalarNode:
        return self.represent_scalar(
            "tag:yaml.org,2002:str", data, style='"' if data == "on" else None
        )


FlowDumper.add_representer(str, FlowDumper.represent_str)
