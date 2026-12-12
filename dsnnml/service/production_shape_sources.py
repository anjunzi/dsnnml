"""Bounded source observations for production Shape, never a design API reader.

Reuse the existing timed CPU preview. It rechecks dataset bytes independently;
only results matching this request's earlier data observation can be consumed.
No caching across requests and no source paths accepted from the public body.
"""

import copy


def production_shape_sources(manager, graph, bindings, dataset_reports):
    if {node.component for node in graph.nodes} != {"CNNFieldEncoder", "LSTMBlackbox"}:
        return None
    node = next(node for node in graph.nodes if node.component == "CNNFieldEncoder")
    binding = node.node_id + ".training_data"
    matches = [item for item in dataset_reports if item.get("binding_name") == binding
               and item.get("contract_id") == "cnn-grid-sequence-v1" and item.get("valid") is True]
    if len(matches) != 1 or binding not in bindings:
        return None
    job_id = node.parameters["source_job_id"]
    item = dict(node_id=node.node_id, source_job_id=job_id,
        source_identity=node.parameters["expected_source_identity"], status="warning",
        weights_verified=False, dataset_rechecked=False, error_codes=[],
        description_zh="来源未核验，不使用默认骨干替代。", artifact_digests={})
    result = dict(source_models={}, evidence=[item])

    def fail(code):
        result["source_models"].clear()
        item.update(status="warning", weights_verified=False, dataset_rechecked=False,
                    artifact_digests={}, error_codes=[code])
        item["description_zh"] = "来源专项检查未通过或与本次数据观察不一致；不解释该来源，也不自动训练。"
        return result

    try:
        if manager.get(job_id) is None:
            return fail("CNN_TEMPORAL_SOURCE_NOT_FOUND")
        from dsnnml.service.cnn_temporal_source_validation import cnn_temporal_source_report

        preview = cnn_temporal_source_report(manager.order_path(job_id).parent,
            dict(recipe_snapshot=graph.to_dict(), artifact=copy.deepcopy(bindings[binding])),
            read_guard=manager.validate_storage_read)
        if not preview["valid"]:
            codes = [error["code"] for error in preview.get("error_items", [])]
            fail("CNN_TEMPORAL_SOURCE_FAILED")
            item["error_codes"] = codes or item["error_codes"]
            return result
        report = preview["report"]
        source, data = report["source"], report["data"]
        observed = matches[0]["observed"]
        if (source["source_job_id"] != job_id
                or source["source_identity"] != node.parameters["expected_source_identity"]
                or source["source_weights_verified"] is not True
                or "sha256:" + data["file_sha256"] != matches[0]["artifact_checksum"]
                or any(data[key] != observed[key] for key in
                       ("dataset_identity", "grids_shape", "targets_shape", "frames", "parameters", "window_counts"))):
            return fail("SHAPE_SOURCE_OBSERVATION_MISMATCH")
        item.update(status="passed", weights_verified=True, dataset_rechecked=True,
            artifact_digests={key: source[key] for key in
                ("order_sha256", "stage_sha256", "checkpoint_sha256", "model_sha256")},
            description_zh="本次限时CPU专项已核验来源权重与固定身份，且数据复验匹配原观察；不证明数据独立性或授予生产资格。")
        result["source_models"][node.node_id] = {"source_job_id": job_id,
            "source_identity": source["source_identity"], "structure": copy.deepcopy(source["structure"])}
        return result
    except (KeyError, ValueError, TypeError, OSError):
        # No source paths, raw snapshots or exception text in a public report.
        return fail("CNN_TEMPORAL_SOURCE_FAILED")
