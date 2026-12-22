"""CLI entry-point settings for the base package."""

CLI_ENTRY_POINT_GROUP = "mobilerun.cli"

# Descriptions avoid importing plugin implementations while rendering root help.
CLI_PLUGIN_HELP = {
    "mcp": "Manage coding-agent MCP connections.",
    "skills": "Manage reusable skills.",
}
