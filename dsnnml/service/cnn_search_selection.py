"""Select from complete validated CNN evidence, never by test-set results."""

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_search_evidence import validate_trial_record
from dsnnml.training.seeded_hpo import evaluate_seeded_candidates


def select_cnn_search(parameters, records):
    candidates = plan_cnn_search(parameters)
    if len(records) != len(candidates):
        raise ValueError("CNN search selection requires every candidate/seed result")
    for index, (record, candidate) in enumerate(zip(records, candidates), 1):
        validate_trial_record(record, index, candidate,
                              require_parameter_count="multi_objective" in parameters["hpo"])
    spec = parameters["hpo"]
    if "repetitions" not in spec:
        if "multi_objective" in spec:
            groups = [{"candidate": i + 1, "trial_numbers": [i + 1],
                       "selection_value": record["best_val_loss"]}
                      for i, record in enumerate(records)]
            return _multi_selection(parameters, records, groups, {})
        return min(range(len(records)), key=lambda i: records[i]["best_val_loss"]), {}
    repetition = spec["repetitions"]
    seeds = repetition["training_seeds"]
    width = len(seeds)
    # Callback reads already verified metrics; it does not repeat training.
    result = evaluate_seeded_candidates(
        lambda params, seed: records[params["candidate"] * width + seeds.index(seed)]["best_val_loss"],
        [{"candidate": index} for index in range(spec["max_trials"])],
        training_seeds=seeds, directions=["minimize"], aggregation=repetition["aggregation"],
        max_evaluations=repetition["max_evaluations"])
    selected_candidate = result.best_params["candidate"]
    selected = selected_candidate * width + seeds.index(repetition["delivery_seed"])
    grouped = []
    for index, trial in enumerate(result.trials):
        grouped.append({"candidate": index + 1,
            "trial_numbers": list(range(index * width + 1, (index + 1) * width + 1)),
            "training_seeds": list(seeds),
            "validation_losses": [row[0] for row in trial.seed_values],
            "mean_validation_loss": trial.mean_values[0],
            "population_std_validation_loss": trial.population_std[0],
            "worst_validation_loss": trial.worst_values[0],
            "selection_value": trial.values[0]})
    report = {"schema_version": "1.1", "strategy": "repeated_seed_finite_candidates",
        "objective": repetition["aggregation"] + "_validation_standardized_mse",
        "candidate_groups": grouped, "selected_candidate": selected_candidate + 1,
        "aggregation": repetition["aggregation"], "delivery_seed": repetition["delivery_seed"],
        "delivery_policy": "predeclared_seed_of_selected_candidate",
        "selection_value": result.best_value}
    if "multi_objective" in spec:
        return _multi_selection(parameters, records, grouped, report)
    return selected, report


def _multi_selection(parameters, records, groups, report):
    from dsnnml.domain.cnn_search_objectives import cnn_trainable_parameter_count
    from dsnnml.training.hpo import Trial, _pareto_front

    spec = parameters["hpo"]["multi_objective"]
    trials = []
    for group in groups:
        counts = []
        for number in group["trial_numbers"]:
            record = records[number - 1]
            observed = record.get("trainable_parameter_count")
            expected = cnn_trainable_parameter_count(record["parameters"])
            if type(observed) is not int or observed != expected:
                raise ValueError("CNN objective parameter count does not match actual architecture evidence")
            counts.append(observed)
        if len(set(counts)) != 1:
            raise ValueError("CNN repeated seeds must share architecture parameter count")
        values = {"validation_standardized_mse": group["selection_value"],
                  "trainable_parameter_count": counts[0]}
        group["objective_values"] = values
        trials.append(Trial({"candidate": group["candidate"]}, tuple(values[name] for name in spec["objectives"])))
    front = _pareto_front(trials, ["minimize"] * 2)
    numbers = [t.params["candidate"] for t in front]
    chosen = min((g for g in groups if g["candidate"] in numbers),
                 key=lambda g: tuple(g["objective_values"][n] for n in spec["selection"]["priority"]))
    repetition = parameters["hpo"].get("repetitions")
    seed_offset = repetition["training_seeds"].index(repetition["delivery_seed"]) if repetition else 0
    selected = chosen["trial_numbers"][seed_offset] - 1
    report.pop("selection_value", None)
    report.update(schema_version="1.2", strategy="pareto_finite_candidates",
        objective="validation_and_trainable_parameter_count", candidate_groups=groups,
        pareto_candidates=numbers, selected_candidate=chosen["candidate"],
        objective_definitions=[{"name": name, "direction": "minimize",
            "unit": "1" if name == "validation_standardized_mse" else "count",
            "aggregation": (repetition["aggregation"] if repetition else "single_seed")
                           if name == "validation_standardized_mse" else "identical_across_seeds",
            "evidence": "validation_best_epoch_mse" if name == "validation_standardized_mse"
                        else "actual_trainable_tensor_elements_verified_against_architecture"}
            for name in spec["objectives"]],
        selection=spec["selection"], selection_values=chosen["objective_values"])
    return selected, report
