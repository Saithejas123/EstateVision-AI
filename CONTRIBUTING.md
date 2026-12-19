# Contributing

We welcome reproducible bug reports, documentation fixes, evaluation improvements and maintainable code changes.

1. Open or review an issue describing the problem and intended change.
2. Fork the repository and create a topic branch.
3. Create a Python 3.12 environment, install `requirements.txt`, and run `python train.py`.
4. Run `python -m unittest discover -s tests -v`. Add tests for new behavior.
5. Open a focused pull request, explaining what changed and any effect on model limitations.

Do not include proprietary datasets, personal information, secrets, model binaries from untrusted sources or live malicious links. For changes affecting research metrics, include your reproducible evaluation setup and limitations. Contributors must have the right to submit their changes.

## Review checklist

- Input handling and validation are tested.
- Research metrics describe the actual dataset and split.
- Private data and generated artifacts are excluded.
- Documentation matches API behavior.
- Security issues are handled privately where practical.
