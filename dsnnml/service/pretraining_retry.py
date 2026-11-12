"""Conservative evidence that a fixed DAG node never reached execution."""

import hashlib
import itertools

from dsnnml.service.checkpoint_integrity import read_manifest


def upstream_failure_precluded_node(source, profile, node_id):
    """Missing progress alone never authorizes starting training again."""
    if source is None:
        return False
    try:
        stages = source / "stages"
        progress = source / "checkpoints/in_progress"
        if stages.resolve(strict=True) != stages.absolute():
            return False
        if progress.is_symlink() or progress.resolve() != progress.absolute():
            return False
        if progress.exists() and next(progress.iterdir(), None) is not None:
            return False
        entries = list(itertools.islice(stages.iterdir(), 129))
        if not entries or len(entries) > 128:
            return False
        nodes = {node.node_id: node.component for node in profile.graph.nodes}
        stage_ids = {node: stage.stage_id for stage in profile.plan.stages for node in stage.node_ids}
        ancestors, pending = set(), [node_id]
        while pending:
            target = pending.pop()
            for edge in profile.graph.edges:
                if edge.target_node == target and edge.source_node not in ancestors:
                    ancestors.add(edge.source_node)
                    pending.append(edge.source_node)
        failure = False
        seen = set()
        for path in entries:
            if path.suffix != ".json" or path.resolve(strict=True) != path.absolute():
                return False
            value, _status = read_manifest(path)
            if not isinstance(value, dict):
                return False
            node = value.get("node_id")
            stage = value.get("stage_id")
            envelope = value.get("execution_envelope")
            if (node not in nodes or node in seen or node == node_id
                    or stage != stage_ids.get(node)
                    or value.get("component") != nodes[node]
                    or not isinstance(envelope, dict)
                    or envelope.get("graph_id") != profile.graph.graph_id
                    or envelope.get("node_id") != node
                    or envelope.get("stage_id") != stage
                    or path.name != hashlib.sha256(f"{stage}\0{node}".encode()).hexdigest()[:20] + ".json"):
                return False
            seen.add(node)
            failure |= node in ancestors and value.get("status") == "failed"
        return failure
    except (OSError, ValueError, TypeError):
        return False
