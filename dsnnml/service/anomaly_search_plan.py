"""Execution-context adapter for the shared pure Transformer search planner."""

from dataclasses import replace

from dsnnml.domain.anomaly_search import anomaly_parameter_count as anomaly_parameter_count
from dsnnml.domain.anomaly_search import plan_anomaly_parameters


def _context(context, parameters):
    return replace(context, payload={"parameters": parameters},
                   envelope=replace(context.envelope, parameters=parameters) if context.envelope else None)


def plan_anomaly_search(context):
    if context.component != "TransformerAnomalyDetector":
        raise ValueError("Transformer search requires TransformerAnomalyDetector")
    return plan_anomaly_parameters(context.parameters)
