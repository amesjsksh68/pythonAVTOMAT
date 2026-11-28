"""Pipeline Completion Predictor (PLAN.md 5.9).

Components are independent; each is tested separately:

- estimator   : DurationStats and DurationEstimator (task duration history)
- remaining   : heuristic estimate of time left for a running task
- critical_path: EF-DP, critical-path reconstruction, bottom levels
- simulator   : discrete-event simulation with worker limit
- sla         : SLA state machine with hysteresis
- forecaster  : orchestration, EventBus subscription, snapshot saving
"""
