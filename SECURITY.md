# Security notes

This is a research-code extract, not a hardened service.

- **Qwen webchat has no authentication.** The public copy binds to `127.0.0.1`
  by default. Do not set `WEBCHAT_HOST=0.0.0.0` or expose the port directly to
  the Internet. Put it behind an authenticating reverse proxy with TLS and
  source restrictions if remote access is needed.
- **Never commit model weights, datasets, API keys, private IPs or server
  logs.** `.gitignore` excludes common weight/log/checkpoint patterns.
- **Prompt/response data may be sensitive.** The webchat stores conversations
  in browser `localStorage`; clear them if another person uses the browser.
- **Untrusted checkpoints:** PyTorch checkpoints are Python pickle-like
  objects. Load only checkpoints you obtained from a trusted source. The
  original code uses `torch.load(..., weights_only=False)` where needed by its
  legacy checkpoint format; that is not safe for arbitrary untrusted files.
- **Research limits:** no guarantee of numerical stability, content safety,
  benchmark validity or production readiness. `Crowl-WM` v5 had later-stage
  gradient-norm instability; the CED local demo is slow and not a long-context
  inference implementation.

If you find a security issue in these scripts, do not open a public issue with
exploit details. Report it privately to the maintainers through the repository
hosting platform's private vulnerability reporting channel, if available.
