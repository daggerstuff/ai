"""Epigenetics benchmark task suite: metric implementations (PIX-5234).

Each metric here backs a task defined in ``task_suite.yaml``. Metrics are
deliberately thin wrappers over numpy/scipy/sklearn so results are
comparable across models; the task spec owns aggregation and pass bars.
"""
