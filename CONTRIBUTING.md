# Contributing to Mobilerun

Thank you for your interest in contributing to Mobilerun! This document provides guidelines and instructions for contributing to the project.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork:
   ```bash
   git clone https://github.com/YOUR_USERNAME/mobilerun.git
   cd mobilerun
   ```
3. Set up your development environment as described below

## Development Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. Install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```

## Making Contributions

1. Create a new branch for your feature:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes following our coding standards:
   - Use type hints for Python functions
   - Follow PEP 8 style guidelines
   - Write descriptive commit messages
   - Update documentation as needed

3. Commit your changes:
   ```bash
   git add .
   git commit -m "feat: add your feature description"
   ```

4. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```

5. Open a Pull Request

## Device boundary

- Implement native actions, observation and lifecycle in [mobilerun-core](https://github.com/droidrun/mobilerun-core). Use its public async API from this repository; do not import driver packages or `adbutils` directly.
- Keep local providers, prompt screens and generic CLI wiring here. Core owns resources and the generic operator contract; `mobilerun agent`, the operator plugin API and the resource tool adapter live in `mobilerun-agents`. See the [package map](mobilerun/README.md) and [agent guide](AGENTS.md).
- Use `AsyncDevice.from_driver()` with a fake driver for framework unit tests. Test native behavior in the core repository. The [architecture tests](tests/unit/architecture/test_layers.py) enforce the public core import boundary in both framework code and tests.

## Documentation

- Update the README.md if you change functionality
- Update [CHANGELOG.md](CHANGELOG.md) with user-visible changes and migration steps
- Add docstrings to new functions and classes
- Update the documentation in [droidrun/mobilerun-docs](https://github.com/droidrun/mobilerun-docs)

## Community

- Join our [Discord server](https://discord.gg/ZZbKEZZkwK) for discussions
- Follow us on [Twitter/X](https://x.com/mobilerun_ai)
- Check our [Documentation](https://docs.mobilerun.ai)
- Report bugs and request features through [GitHub Issues](https://github.com/droidrun/mobilerun/issues)

## Security Checks

To ensure the security of the codebase, we have integrated security checks using `bandit` and `safety`. These tools help identify potential security issues in the code and dependencies.

### Running Security Checks

Before submitting any code, please run the following security checks:

1. **Bandit**: A tool to find common security issues in Python code.
   ```bash
   bandit -r mobilerun
   ```

2. **Safety**: A tool to check your installed dependencies for known security vulnerabilities.
   ```bash
   safety scan
   ```

## Pull Request Process

1. Update documentation for any modified functionality
2. Update the changelog if applicable
3. Get at least one code review from a maintainer
4. Once approved, a maintainer will merge your PR

## Release Process

Releases are handled by the maintainers. Version numbers follow [Semantic Versioning](https://semver.org/).

## Questions?

If you have questions about contributing:
1. Check existing GitHub issues
2. Ask in our Discord server
3. Open a new GitHub issue for complex questions

Thank you for contributing to Mobilerun! 🚀

## Language

English is the preferred language for all contributions, including:
- Code comments
- Documentation
- Commit messages
- Pull requests
- Issue reports
- Community discussions

## Tests and formatting

Initialize the skills submodule after cloning: `git submodule update --init`.
The project requires Python 3.11–3.13. With the development environment above:

```bash
pytest tests/unit
pytest --smoke tests/unit/smoke/test_00_requirements.py -s
black --check --diff .
black .
ruff check .
```

The normal unit run skips opt-in smoke tests. The requirements check is read-only; the full `pytest --smoke tests/unit/smoke` suite exercises real devices and cloud resources and can incur charges. Read [smoke setup and cleanup](tests/unit/smoke/README.md) before opting in. CI checks Black 26.10.1 using `--check --diff --verbose`; Ruff is an additional local check, not the Black CI job.
