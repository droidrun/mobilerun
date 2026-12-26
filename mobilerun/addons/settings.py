"""Entry-point groups supported by the base package."""

CLI_ENTRY_POINT_GROUP = "mobilerun.cli"
OPERATOR_CLI_ENTRY_POINT_GROUP = "mobilerun.operator_cli"
OPERATOR_ENTRY_POINT_GROUP = "mobilerun.operators"

# Descriptions avoid importing plugin implementations while rendering root help.
CLI_PLUGIN_HELP = {
    "macro": "Record and replay device macros.",
    "mcp": "Manage coding-agent MCP connections.",
    "skills": "Manage reusable skills.",
}
