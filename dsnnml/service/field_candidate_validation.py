"""FieldSurrogate branch of the shared timed, read-only candidate preview."""

import re
import uuid


def validate_field_candidate(parent, order_path, recipe, body, report):
    from dsnnml.service.candidate_parent import CandidateParentError
    from dsnnml.service.candidate_validation import _issue
    from dsnnml.service.field_candidate_assessment import (
        FieldAssessmentDataError,
        open_field_assessment_data,
        validate_field_assessment_files,
    )
    from dsnnml.service.field_candidate_runtime import open_prepared_field_candidate

    report["submission_status"] = "conditional"
    code = "CANDIDATE_CONFIGURATION_INVALID"
    message = "候选须保持固定 FieldSurrogate 父配方，训练预算和评估数据声明必须符合合同。"

    def checkpoint(point):
        nonlocal code, message
        if point.startswith("field_candidate_parent"):
            code = "CANDIDATE_SNAPSHOT_INVALID"
            message = "父订单、完成预算、快照、POD/RBF/归一化或阶段身份不符合冻结继承规则。"
        elif point.startswith("field_candidate_data"):
            code = "CANDIDATE_DATASET_INVALID"
            message = "新增数据须为本地版本与 SHA-256 固定的五数组 NPZ，变量、时间窗和有限数值满足合同。"
        elif point == "field_candidate_identity":
            code = "CANDIDATE_DATASET_INVALID"
            message = "实际条件/粗场训练内容必须不同于直接父模型，且坐标顺序、变量和批量预算保持兼容。"

    try:
        requested = (body["device"] or parent.get("device", "cpu")).strip().lower()
        # Do not probe/initialize a GPU for this CPU-only candidate path.
        if requested != "cpu":
            valid_gpu = requested == "gpu" or re.fullmatch(r"cuda(?::[0-9]+)?", requested) is not None
            return _issue(report, "COMPUTE_DEVICE_UNSUPPORTED" if valid_gpu else "INVALID_COMPUTE_DEVICE",
                "FieldSurrogate 候选预检当前仅支持 CPU；不会探测 GPU，也不会自动降级。")
        report["resolved_device"] = "cpu"
        report["checked"].append("device_availability")
        preview = order_path.parent.parent / ("preview-" + uuid.uuid4().hex)
        with open_prepared_field_candidate(preview, recipe, body["artifact"], check=checkpoint) as prepared:
            with open_field_assessment_data(body["artifact"], parent=prepared.parent, stride=prepared.evidence["stride"]):
                pass
            report["observed_hashes"].update(dataset_sha256=body["artifact"]["checksum"][7:].lower(),
                field_dataset_sha256=prepared.dataset_fingerprint["sha256"],
                training_fields_sha256=prepared.dataset_fingerprint["training_sha256"])
            report["checked"].extend(["candidate_configuration", "snapshot_tensor_state", "frozen_parent_recipe",
                "frozen_parent_pod_rbf", "normalization", "condition_field_windows", "new_dataset_structure",
                "new_dataset_identity", "batch_activation_estimate"])
            if body["assessment"] is not None:
                files = validate_field_assessment_files(body["assessment"], parent=prepared.parent,
                    stride=prepared.evidence["stride"])
                report["assessment_files"] = files
                report["assessment_status"] = "files_validated"
                report["checked"].extend(role + "_files" for role in files)
        report["eligible"] = True
        return report
    except FieldAssessmentDataError as exc:
        return _issue(report, "CANDIDATE_" + exc.role.upper() + "_INVALID",
            "固定评估数据的摘要、版本、变量顺序、有序坐标、时间窗或测试步数预算不符合父合同。")
    except CandidateParentError as exc:
        return _issue(report, exc.code, exc.message_zh)
    except Exception:
        return _issue(report, code, message)
