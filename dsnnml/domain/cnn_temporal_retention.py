"""Conservative retention contract for frozen CNN -> LSTM Runs.

Pure policy: no filesystem access, reference discovery, expiry or deletion.
"""


def requires_cnn_temporal_retention(recipe):
    """Conservatively protect the pair, including incomplete/extended recipes.

    This is not graph admission. Malformed graphs must not grant deletion rights.
    """
    if not isinstance(recipe, dict) or not isinstance(recipe.get("nodes"), list):
        return False
    names = {node.get("component") for node in recipe["nodes"]
             if isinstance(node, dict) and isinstance(node.get("component"), str)}
    return {"CNNFieldEncoder", "LSTMBlackbox"}.issubset(names)


def cnn_temporal_retention_policy():
    def group(role, paths, description):
        return {"role": role, "relative_path_patterns": paths, "action": "retain",
                "description_zh": description}
    return {
        "contract": "cnn-temporal-retention-v1", "execution_shape": "cnn_temporal_v1",
        "default_action": "retain", "automatic_cleanup": False, "cleanup_supported": False,
        "retention_days": None, "scope": "all_run_states",
        "artifact_validation_endpoint": "POST /jobs/{job_id}/cnn-temporal-artifacts/validate",
        "semantic_validation_endpoint": "POST /jobs/{job_id}/cnn-temporal-semantics/validate",
        "semantic_validation_scope": "feature_source_model_and_optimizer",
        "semantic_validation_description_zh": "独立只读检查成功固定组合的特征、实际数据、CNN来源、完整模型/Adam/随机状态及最佳权重交付绑定；不重算特征或ONNX预测，不训练，不证明实际恢复或授权删除。",
        "reference_inspection_endpoint": "GET /jobs/{job_id}/references",
        "cleanup_preview_endpoint": "POST /jobs/{job_id}/cnn-temporal-cleanup/preview",
        "integrity_verified": False, "references_checked": False,
        "description_zh": "固定冻结CNN→LSTM的保留规则，不是当前Run的文件完整性、空间统计或删除授权；未设自动到期日。",
        "artifacts": [
            group("training_recovery", ["cnn_temporal_training/"],
                  "完整epoch权重、Adam、随机状态和检查点指针；失败续训及已提交交付重验依赖它，成功后也保留。"),
            group("frozen_features", ["cnn_temporal_features.npz"],
                  "固定来源特征及身份；恢复时需核验，不作为可随意删除的普通缓存。"),
            group("internal_delivery", ["cnn_temporal_delivery.json", ".cnn-temporal-delivery-*/"],
                  "内部提交凭据和对应生成目录；表面重复的模型仍参与交付一致性重验，禁止仅按目录年龄清理。"),
            group("published_delivery", ["cnn_temporal_publication.json", "cnn_temporal/", "onnx/blackbox_step.onnx", "card.json"],
                  "公开下载、评估报告、原生推理权重、不可变基础卡及登记凭据；原生推理权重不能代替训练检查点。"),
            group("run_evidence", ["cnn_temporal_runtime.json", "stages/", "events.jsonl"],
                  "不可变运行配置、阶段记录和训练事件，保留用于重试、来源追溯及进度解释；其余运行记录也不由本策略删除。"),
        ],
        "external_dependencies": [
            {"role": "source_cnn_run", "description_zh": "保留source_job_id指向的CNN来源及其原始结构、权重、归一化和身份；本Run成功不代表来源可删除。"},
            {"role": "dataset_artifact", "description_zh": "重试会重验固定URI及摘要的数据制品；业务版本与长期存储由外部维护，物化副本需保留或在原位置按相同摘要重新物化，不能修改原Run绑定。"},
            {"role": "resume_source_run", "description_zh": "重试来源Run包含不可变配置与恢复证据；目标Run完成不自动授权清理来源。"},
        ],
        "limitations_zh": [
            "路径仅为说明性相对模式，不可直接用作递归删除命令。未知文件默认保留。",
            "当前专用恢复目录不进入通用checkpoints/in_progress保留索引；通用保留天数不适用于本合同。",
            "已提供有限引用盘点和只读阻断预演；未实现完整引用覆盖、显式清理执行或制品迁移，不因成功或验收通过自动释放。",
        ],
    }
