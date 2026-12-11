"""Run `python -m speculators.train` and also write every metrics record (incl. per-step profile) to $METRICS_JSONL."""

import json
import logging
import os
import runpy

import speculators.train.cli as cli


class JsonlHandler(logging.Handler):
    def __init__(self, path: str):
        super().__init__()
        self.file = open(path, "a")  # noqa: SIM115

    def emit(self, record: logging.LogRecord) -> None:
        if not isinstance(record.msg, dict) or getattr(record, "hparams", False):
            return
        row = {"t": record.created, "step": getattr(record, "step", None), **record.msg}
        self.file.write(json.dumps(row, default=str) + "\n")
        self.file.flush()


def setup_with_jsonl(*args, **kwargs):
    original_setup(*args, **kwargs)
    # Insert first, so console formatting cannot mutate the record before we see it.
    logging.getLogger("speculators.metrics").handlers.insert(0, JsonlHandler(os.environ["METRICS_JSONL"]))


if os.environ.get("SLOT_LOADER") == "1":  # prototype loader with pinned shared-memory slots
    import slots_loader

    slots_loader.install()
original_setup = cli.setup_metric_logger
cli.setup_metric_logger = setup_with_jsonl
runpy.run_module("speculators.train", run_name="__main__", alter_sys=True)
